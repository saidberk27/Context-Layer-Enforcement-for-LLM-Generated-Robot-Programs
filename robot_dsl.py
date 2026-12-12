"""Robot programlama dili (DSL): dogrulama (AST) + kare kare calistirma + insan-okur aciklama.

Program, guvenli bir Python alt kumesidir (eval/exec YOK; metin ast ile dogrulanir ve ozel bir
yorumlayici ile calistirilir):
    sayilar, True/False, "metin" (nesne adi), degiskenler, + - * / // %, karsilastirma, and/or/not
    if / elif / else,  while,  for i in range(...),  break, continue,  def f(a, b): ... return
    komut / sensor cagrilari (asagidaki PRIMS tablosu)
Liste, sozluk, nitelik erisimi, import, print, lambda vb. YOKTUR.

Calistirma modeli: ProgramRunner bir "niyet" (intent) uretecidir. Ana dongu her karede step() cagirir,
donen sozlugu klavye girdisi gibi uygular:
    {"moves": [(ai2thor_action, metre)], "yaw": derece, "pitch": derece,
     "interact": "primary"|"drop", "sense": True}
"sense": bu karenin sonunda algiyi (derinlik + nesne algilayici) hemen guncelle.
Ana dongu hareket engellendiyse step({"blocked": True}) ile bildirir.
Robotun bildigi her sey robot_map.Robot icindedir (sensorler, harita, hafiza).
"""
import ast
import math
import operator
import time

import robot_map as rm
from robot_map import wrap

AI_MOVE_STEP = 0.10       # metre / kare
AI_TURN_STEP = 4.0        # derece / kare
NAV_PITCH = 30.0          # gezinirken kamera egimi: yakin zemin ve alcak engeller gorunsun
PITCH_MIN, PITCH_MAX = -30.0, 60.0
STOP_DIST = 0.45          # move_until_blocked: engele bu kadar yaklasinca dur
MAX_CHARS = 6000
MAX_LINES = 150
MAX_DEPTH = 6             # ic ice blok sayisi
MAX_LOOP = 1000           # range(...) en fazla tur
MAX_NUM = 100000.0
MAX_STR = 40
STATEMENT_BUDGET = 60000  # bir programda calistirilabilecek en fazla ifade sayisi
CALL_DEPTH = 8
SLICE = 300               # eylemsiz bu kadar ifadeden sonra bir kare birak (arayuz donmasin)

OPPOSITE = {"MoveAhead": "MoveBack", "MoveBack": "MoveAhead",
            "MoveLeft": "MoveRight", "MoveRight": "MoveLeft"}
REL = {"MoveAhead": 0.0, "MoveBack": 180.0, "MoveLeft": -90.0, "MoveRight": 90.0}


class ProgramError(Exception):
    pass


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Return(Exception):
    def __init__(self, value):
        super().__init__()
        self.value = value


def fmt_num(x):
    x = float(x)
    if math.isinf(x) or math.isnan(x):
        return str(x)
    return str(int(x)) if x == int(x) else str(round(x, 2))


def _n(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ProgramError("arguman bir sayi olmali")
    return float(v)


def _s(v):
    if not isinstance(v, str):
        raise ProgramError('arguman bir metin olmali (ornek: "Sofa")')
    return v


def _arith(v):
    if isinstance(v, (bool, int, float)):
        return float(v)
    raise ProgramError("islem icin sayi bekleniyordu")


# --------------------------------------------------------------------------------------
# Eylemler (uretecler: her yield = bir kare; donus degeri programa doner)
# --------------------------------------------------------------------------------------
def _walk(rt, action, meters, sense=False, quiet=False):
    """meters kadar yuru (negatifse ters yone). -> True (tamam) / False (engel)."""
    act, total = action, _n(meters)
    if total < 0:
        act, total = OPPOSITE[action], -total
    done = 0.0
    while done < total - 1e-6:
        step = min(AI_MOVE_STEP, total - done)
        done += step
        fb = yield {"moves": [(act, step)], "progress": done / total, "sense": sense}
        if fb and fb.get("blocked"):
            rt.robot.mark_blocked(REL[act])
            if not quiet:
                rt.note("engel var, hareket durdu")
            return False
    return True


def _rot(rt, key, sign, deg):
    """key: 'yaw' | 'pitch'. sign=+1: saga / asagi. Negatif derece ters yone doner."""
    d = _n(deg)
    s = sign if d >= 0 else -sign
    total = remaining = abs(d)
    while remaining > 1e-6:
        step = min(AI_TURN_STEP, remaining)
        remaining -= step
        yield {key: s * step, "progress": 1.0 - remaining / total}


def _look(rt):
    """Bir kare bekle: algi guncellensin (sensor okumadan once)."""
    yield {"sense": True}


def _set_pitch(rt, target):
    target = max(PITCH_MIN, min(PITCH_MAX, _n(target)))
    delta = target - rt.robot.pitch
    if abs(delta) > 0.1:
        yield from _rot(rt, "pitch", +1, delta)


def _posture(rt):
    """Gezinme durusu: kamera yeterince asagi bakmiyorsa egimi NAV_PITCH yap."""
    if rt.robot.pitch < NAV_PITCH - 5.0:
        yield from _set_pitch(rt, NAV_PITCH)


def _mv(action):
    def prim(rt, m):
        ok = yield from _walk(rt, action, m)
        return ok
    return prim


def _turn(key, sign):
    def prim(rt, deg):
        yield from _rot(rt, key, sign, deg)
    return prim


def p_set_pitch(rt, deg):
    yield from _set_pitch(rt, deg)


def p_move_until_blocked(rt, max_m=30.0):
    """Onde engel (derinlik sensoru) ya da carpma olana kadar ileri yuru. -> yurunen mesafe."""
    limit = _n(max_m)
    yield from _posture(rt)
    yield {"sense": True}
    total = 0.0
    while total < limit - 1e-6:
        if rt.robot.clearance(0.0, 1.5) < STOP_DIST:
            break
        step = min(AI_MOVE_STEP, limit - total)
        fb = yield {"moves": [("MoveAhead", step)], "sense": True,
                    "progress": min(1.0, total / limit)}
        if fb and fb.get("blocked"):
            rt.robot.mark_blocked(0.0)
            break
        total += step
    return round(total, 2)


def p_scan(rt):
    """Yerinde 360 derece don; haritayi ve nesne hafizasini guncelle."""
    yield from _posture(rt)
    yield {"sense": True}
    yield from _rot(rt, "yaw", +1, 360)
    yield {"sense": True}


def p_face(rt, x, y):
    """Harita noktasina (x, y) dogru don."""
    r = rt.robot
    dx, dy = _n(x) - r.x, _n(y) - r.y
    if math.hypot(dx, dy) < 0.05:
        return True
    d = wrap(math.degrees(math.atan2(dx, dy)) - r.th)
    yield from _rot(rt, "yaw", +1, d)
    return True


def p_goto(rt, x, y, tol=0.25):
    """Haritada yol planla ve (x, y) noktasina git; engel cikarsa yeniden planla. -> ulasildi mi."""
    r = rt.robot
    gx, gy, tol = _n(x), _n(y), max(0.1, _n(tol))
    yield from _posture(rt)
    fails = 0
    for _ in range(80):
        yield {"sense": True}
        if math.hypot(gx - r.x, gy - r.y) <= tol:
            return True
        wp = r.plan_step(gx, gy)
        if wp is None:
            rt.note("yol bulunamadi")
            return False
        d = wrap(math.degrees(math.atan2(wp[0] - r.x, wp[1] - r.y)) - r.th)
        if abs(d) > 2.0:
            yield from _rot(rt, "yaw", +1, d)
        dist = min(math.hypot(wp[0] - r.x, wp[1] - r.y), 0.8)
        ok = yield from _walk(rt, "MoveAhead", dist, sense=True, quiet=True)
        if not ok:
            fails += 1
            if fails >= 4:
                rt.note("hedefe giderken tekrar tekrar engele takildi")
                return False
    rt.note("hedefe varilamadi (adim siniri)")
    return False


def _explore_step(rt):
    """En yakin bilinmeyen sinira git ve orada etrafi tara. -> False: kesfedilecek yer kalmadi."""
    r = rt.robot
    tgt = r.next_frontier()
    if tgt is None:
        return False
    yield from p_goto(rt, tgt[0], tgt[1], 0.3)
    r.ban_frontier(tgt[0], tgt[1])
    yield from p_scan(rt)
    return True


def p_explore(rt, max_steps=40):
    """Bilinmeyen alan kalmayana dek gez ve haritayi cikar. -> tamamen kesfedildi mi."""
    steps = int(_n(max_steps))
    yield from p_scan(rt)
    for _ in range(steps):
        more = yield from _explore_step(rt)
        if not more:
            return True
    return rt.robot.next_frontier() is None


def p_find(rt, name, max_steps=30):
    """Nesne (etiket) hafizada degilse kesfederek ara. -> bulundu mu."""
    r = rt.robot
    name, steps = _s(name), int(_n(max_steps))
    if r.nearest_landmark(name):
        return True
    yield from p_scan(rt)
    for _ in range(steps):
        if r.nearest_landmark(name):
            return True
        more = yield from _explore_step(rt)
        if not more:
            break
    found = r.nearest_landmark(name) is not None
    if not found:
        rt.note(f"'{name}' bulunamadi")
    return found


def p_goto_object(rt, name, stand=0.9):
    """Nesnenin yanina (stand m uzaga) git ve ona don. Hafizada yoksa once arar. -> basarili mi."""
    r = rt.robot
    name = _s(name)
    stand = max(0.4, _n(stand))
    hit = r.nearest_landmark(name)
    if not hit:
        ok = yield from p_find(rt, name)
        if not ok:
            return False
        hit = r.nearest_landmark(name)
    ox, oy, oh = hit[1]["x"], hit[1]["y"], hit[1]["h"]
    dz = rm.CAM_HEIGHT - oh                       # etkilesim menzili ~1.4 m (3 boyutlu)
    stand = min(stand, max(0.35, math.sqrt(max(0.0, 1.35 ** 2 - dz * dz))))
    base = math.atan2(r.x - ox, r.y - oy)         # nesneden robota yon
    for off in (0, 45, -45, 90, -90, 135, -135, 180):
        a = base + math.radians(off)
        sx, sy = ox + stand * math.sin(a), oy + stand * math.cos(a)
        if r.plan_step(sx, sy) is None:
            continue
        ok = yield from p_goto(rt, sx, sy, 0.2)
        if ok:
            yield from p_face(rt, ox, oy)
            return True
    rt.note(f"'{name}' yanina gidilemedi")
    return False


def p_aim(rt, name):
    """Nesneye don ve kamerayi egerek nisangahi ustune getir. -> nisangah nesne uzerinde mi."""
    r = rt.robot
    name = _s(name)
    hit = r.nearest_landmark(name)
    if not hit:
        return False
    lm = hit[1]
    yield from p_face(rt, lm["x"], lm["y"])
    yield {"sense": True}
    vis = r.visible_match(name)
    if not vis:                                   # kadrajda degil: kamerayi egerek ara
        for pt in (45.0, 60.0, 20.0):
            yield from _set_pitch(rt, pt)
            yield {"sense": True}
            vis = r.visible_match(name)
            if vis:
                break
    if vis and abs(vis["bearing"]) > 2.0:
        yield from _rot(rt, "yaw", +1, vis["bearing"])
        yield {"sense": True}
        vis = r.visible_match(name)
    if vis:
        rng, h = vis["rng"], vis["h"]
    else:
        rng = math.hypot(lm["x"] - r.x, lm["y"] - r.y)
        h = lm["h"]
    base = math.degrees(math.atan2(rm.CAM_HEIGHT - h, max(rng, 0.2)))
    for dp in (0, 4, -4, 8, -8, 12, -12):
        yield from _set_pitch(rt, base + dp)
        yield {"sense": True}
        c = r.crosshair
        if c and rm.name_match(c[0], name):
            return True
    rt.note(f"'{name}' uzerine nisan alinamadi")
    return False


def _approach(rt, name):
    ok = yield from p_goto_object(rt, name)
    if not ok:
        return False
    ok = yield from p_aim(rt, name)
    return ok


def p_pick_up(rt, name):
    """Nesneyi bul, yanina git, nisan al ve al. -> alindi mi."""
    if rt.robot.held:
        rt.note("elin dolu")
        return False
    ok = yield from _approach(rt, name)
    if not ok:
        # nisan tam oturmadiysa bile yakindaysa dene: alma yardimcisi nisangaha yakin nesneyi alir
        hit = rt.robot.nearest_landmark(name)
        if not hit or rt.robot.rel(hit[1]["x"], hit[1]["y"])[0] > 1.4:
            return False
    yield {"interact": "primary"}
    yield {}
    yield {}
    got = bool(rt.robot.held)
    if got:
        rt.robot.forget(name)
    else:
        rt.note(f"'{name}' alinamadi")
    return got


def p_put_on(rt, name):
    """Eldekini verilen yuzeyin (masa, sehpa...) ustune koy. -> konuldu mu."""
    if not rt.robot.held:
        rt.note("elin bos")
        return False
    ok = yield from _approach(rt, name)
    if not ok:
        return False
    yield {"interact": "primary"}
    yield {}
    yield {}
    done = not rt.robot.held
    if not done:
        rt.note(f"'{name}' ustune konulamadi")
    return done


def p_interact(rt):
    yield {"interact": "primary"}
    yield {}


def p_drop(rt):
    yield {"interact": "drop"}
    yield {}


def p_wait(rt, sec):
    dur = max(0.0, min(_n(sec), 30.0))
    end = time.time() + dur
    while time.time() < end:
        yield {"progress": 1.0 - (end - time.time()) / dur}


# --------------------------------------------------------------------------------------
# Sensorler
# --------------------------------------------------------------------------------------
def _dir(angle):
    def sensor(rt):
        yield from _look(rt)
        return round(rt.robot.clearance(angle, 10.0), 2)
    return sensor


def s_clearance(rt, a):
    yield from _look(rt)
    return round(rt.robot.clearance(_n(a), 10.0), 2)


def s_most_open(rt):
    yield from _look(rt)
    return rt.robot.most_open_direction()


def s_see(rt, name):
    yield from _look(rt)
    return rt.robot.visible_match(_s(name)) is not None


def _need(rt, name):
    hit = rt.robot.nearest_landmark(_s(name))
    if not hit:
        raise ProgramError(f"'{name}' hafizada yok (once find/scan/explore kullan)")
    return hit[1]


def f_known(rt, name):
    return rt.robot.nearest_landmark(_s(name)) is not None


def f_obj_x(rt, name):
    return round(_need(rt, name)["x"], 2)


def f_obj_y(rt, name):
    return round(_need(rt, name)["y"], 2)


def f_distance_to(rt, name):
    lm = _need(rt, name)
    return round(rt.robot.rel(lm["x"], lm["y"])[0], 2)


def f_bearing_to(rt, name):
    lm = _need(rt, name)
    return round(rt.robot.rel(lm["x"], lm["y"])[1], 1)


def f_holding(rt):
    return rt.robot.held


def f_say(rt, v):
    rt.say(v if isinstance(v, str) else fmt_num(_n(v)))


def _pure_round(a, n=0):
    return round(_n(a), int(_n(n)))


# isim -> (tur, en az arguman, en cok arguman, fonksiyon)
#   gen  : uretec; rt ilk arguman (kare uretir, deger dondurur)
#   fn   : duz fonksiyon; rt ilk arguman (kare uretmez)
#   pure : saf matematik
PRIMS = {
    "move_forward": ("gen", 1, 1, _mv("MoveAhead")),
    "move_backward": ("gen", 1, 1, _mv("MoveBack")),
    "move_left": ("gen", 1, 1, _mv("MoveLeft")),
    "move_right": ("gen", 1, 1, _mv("MoveRight")),
    "turn_right": ("gen", 1, 1, _turn("yaw", +1)),
    "turn_left": ("gen", 1, 1, _turn("yaw", -1)),
    "look_down": ("gen", 1, 1, _turn("pitch", +1)),     # ai2thor: pozitif horizon = asagi bak
    "look_up": ("gen", 1, 1, _turn("pitch", -1)),
    "set_pitch": ("gen", 1, 1, p_set_pitch),
    "move_until_blocked": ("gen", 0, 1, p_move_until_blocked),
    "scan": ("gen", 0, 0, p_scan),
    "explore": ("gen", 0, 1, p_explore),
    "goto": ("gen", 2, 3, p_goto),
    "face": ("gen", 2, 2, p_face),
    "find": ("gen", 1, 2, p_find),
    "goto_object": ("gen", 1, 2, p_goto_object),
    "aim": ("gen", 1, 1, p_aim),
    "pick_up": ("gen", 1, 1, p_pick_up),
    "put_on": ("gen", 1, 1, p_put_on),
    "interact": ("gen", 0, 0, p_interact),
    "drop": ("gen", 0, 0, p_drop),
    "wait": ("gen", 1, 1, p_wait),
    "say": ("fn", 1, 1, f_say),
    # sensorler
    "front": ("gen", 0, 0, _dir(0.0)),
    "back": ("gen", 0, 0, _dir(180.0)),
    "left": ("gen", 0, 0, _dir(-90.0)),
    "right": ("gen", 0, 0, _dir(90.0)),
    "clearance": ("gen", 1, 1, s_clearance),
    "most_open_direction": ("gen", 0, 0, s_most_open),
    "see": ("gen", 1, 1, s_see),
    "known": ("fn", 1, 1, f_known),
    "obj_x": ("fn", 1, 1, f_obj_x),
    "obj_y": ("fn", 1, 1, f_obj_y),
    "distance_to": ("fn", 1, 1, f_distance_to),
    "bearing_to": ("fn", 1, 1, f_bearing_to),
    "holding": ("fn", 0, 0, f_holding),
    "pos_x": ("fn", 0, 0, lambda rt: round(rt.robot.x, 2)),
    "pos_y": ("fn", 0, 0, lambda rt: round(rt.robot.y, 2)),
    "heading": ("fn", 0, 0, lambda rt: round(rt.robot.th, 1)),
    "camera_pitch": ("fn", 0, 0, lambda rt: round(rt.robot.pitch, 1)),
    # saf matematik
    "abs": ("pure", 1, 1, lambda a: abs(_n(a))),
    "min": ("pure", 2, 4, lambda *a: min(_n(x) for x in a)),
    "max": ("pure", 2, 4, lambda *a: max(_n(x) for x in a)),
    "round": ("pure", 1, 2, _pure_round),
    "int": ("pure", 1, 1, lambda a: int(_n(a))),
    "sqrt": ("pure", 1, 1, lambda a: math.sqrt(_n(a))),
    "sin": ("pure", 1, 1, lambda a: math.sin(math.radians(_n(a)))),
    "cos": ("pure", 1, 1, lambda a: math.cos(math.radians(_n(a)))),
    "atan2": ("pure", 2, 2, lambda y, x: math.degrees(math.atan2(_n(y), _n(x)))),
    "distance": ("pure", 4, 4, lambda a, b, c, d: math.hypot(_n(c) - _n(a), _n(d) - _n(b))),
}

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
        ast.Gt: operator.gt, ast.GtE: operator.ge}


# --------------------------------------------------------------------------------------
# Dogrulama
# --------------------------------------------------------------------------------------
def _else_id(s):
    """If'in 'aksi halde' blogu icin sahte satir numarasi (talimat kutusunda baslik olarak)."""
    return s.orelse[0].lineno - 0.5


def _body_lines(stmts):
    """Bir govdedeki (ic ice dahil) tum ifadelerin satir numaralari."""
    out = set()
    for s in stmts:
        out.add(s.lineno)
        if isinstance(s, (ast.For, ast.While, ast.If, ast.FunctionDef)):
            out |= _body_lines(s.body)
            if getattr(s, "orelse", None):
                out.add(_else_id(s))
                out |= _body_lines(s.orelse)
    return out


class _Validator:
    def __init__(self, tree):
        self.tree = tree
        self.defs = {}
        for s in tree.body:
            if isinstance(s, ast.FunctionDef):
                if s.name in PRIMS or s.name in self.defs or s.name.startswith("__"):
                    raise ProgramError(f"Satir {s.lineno}: '{s.name}' fonksiyon adi kullanilamaz")
                a = s.args
                if (a.posonlyargs or a.vararg or a.kwonlyargs or a.kwarg or a.defaults
                        or a.kw_defaults or s.decorator_list or s.returns):
                    raise ProgramError(f"Satir {s.lineno}: fonksiyonlarda sadece duz parametreler desteklenir")
                self.defs[s.name] = len(a.args)

    def run(self):
        self.block(self.tree.body, 0, False, False, True)

    def var(self, name, ln):
        if name in PRIMS or name in self.defs or name.startswith("__"):
            raise ProgramError(f"Satir {ln}: '{name}' ayrilmis bir ad, degisken adi olamaz")

    def block(self, stmts, depth, in_func, in_loop, top=False):
        if depth > MAX_DEPTH:
            raise ProgramError(f"Satir {stmts[0].lineno}: cok fazla ic ice blok")
        for s in stmts:
            ln = s.lineno
            if isinstance(s, ast.Expr):
                if not isinstance(s.value, ast.Call):
                    raise ProgramError(f"Satir {ln}: tek basina ifade yerine komut cagir")
                self.expr(s.value, ln)
            elif isinstance(s, ast.Assign):
                if len(s.targets) != 1 or not isinstance(s.targets[0], ast.Name):
                    raise ProgramError(f"Satir {ln}: sadece 'ad = ifade' atamasi desteklenir")
                self.var(s.targets[0].id, ln)
                self.expr(s.value, ln)
            elif isinstance(s, ast.AugAssign):
                if (not isinstance(s.target, ast.Name)
                        or type(s.op) not in (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                    raise ProgramError(f"Satir {ln}: sadece += -= *= /= desteklenir")
                self.var(s.target.id, ln)
                self.expr(s.value, ln)
            elif isinstance(s, ast.If):
                self.expr(s.test, ln)
                self.block(s.body, depth + 1, in_func, in_loop)
                if s.orelse:
                    self.block(s.orelse, depth + 1, in_func, in_loop)
            elif isinstance(s, ast.While):
                if s.orelse:
                    raise ProgramError(f"Satir {ln}: while-else desteklenmiyor")
                self.expr(s.test, ln)
                self.block(s.body, depth + 1, in_func, True)
            elif isinstance(s, ast.For):
                it = s.iter
                ok = (isinstance(it, ast.Call) and isinstance(it.func, ast.Name)
                      and it.func.id == "range" and 1 <= len(it.args) <= 3 and not it.keywords
                      and isinstance(s.target, ast.Name) and not s.orelse)
                if not ok:
                    raise ProgramError(f"Satir {ln}: sadece 'for i in range(...):' desteklenir")
                self.var(s.target.id, ln)
                for a in it.args:
                    self.expr(a, ln)
                self.block(s.body, depth + 1, in_func, True)
            elif isinstance(s, (ast.Break, ast.Continue)):
                if not in_loop:
                    raise ProgramError(f"Satir {ln}: break/continue sadece dongu icinde kullanilir")
            elif isinstance(s, ast.Pass):
                pass
            elif isinstance(s, ast.Return):
                if not in_func:
                    raise ProgramError(f"Satir {ln}: return sadece fonksiyon icinde kullanilir")
                if s.value is not None:
                    self.expr(s.value, ln)
            elif isinstance(s, ast.FunctionDef):
                if not top:
                    raise ProgramError(f"Satir {ln}: fonksiyon sadece en ustte tanimlanabilir")
                for a in s.args.args:
                    self.var(a.arg, ln)
                self.block(s.body, depth + 1, True, False)
            else:
                raise ProgramError(f"Satir {ln}: desteklenmeyen ifade")

    def expr(self, n, ln, depth=0):
        if depth > 30:
            raise ProgramError(f"Satir {ln}: ifade cok karmasik")
        d = depth + 1
        if isinstance(n, ast.Constant):
            v = n.value
            if isinstance(v, bool):
                return
            if isinstance(v, (int, float)):
                if abs(v) > MAX_NUM:
                    raise ProgramError(f"Satir {ln}: sayi cok buyuk ({v})")
                return
            if isinstance(v, str) and len(v) <= MAX_STR:
                return
            raise ProgramError(f"Satir {ln}: desteklenmeyen sabit")
        if isinstance(n, ast.Name):
            if n.id.startswith("__"):
                raise ProgramError(f"Satir {ln}: gecersiz ad")
            return
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd, ast.Not)):
            return self.expr(n.operand, ln, d)
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            self.expr(n.left, ln, d)
            return self.expr(n.right, ln, d)
        if isinstance(n, ast.BoolOp):
            for v in n.values:
                self.expr(v, ln, d)
            return
        if isinstance(n, ast.Compare) and all(type(o) in _CMP for o in n.ops):
            self.expr(n.left, ln, d)
            for c in n.comparators:
                self.expr(c, ln, d)
            return
        if isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name):
                raise ProgramError(f"Satir {ln}: bilinmeyen komut")
            name = n.func.id
            if n.keywords:
                raise ProgramError(f"Satir {ln}: {name}() anahtar kelime argumani almaz")
            if name in PRIMS:
                lo, hi = PRIMS[name][1], PRIMS[name][2]
            elif name in self.defs:
                lo = hi = self.defs[name]
            else:
                raise ProgramError(f"Satir {ln}: bilinmeyen komut '{name}'")
            if not lo <= len(n.args) <= hi:
                want = str(lo) if lo == hi else f"{lo}-{hi}"
                raise ProgramError(f"Satir {ln}: {name}() {want} arguman alir")
            for a in n.args:
                self.expr(a, ln, d)
            return
        raise ProgramError(f"Satir {ln}: desteklenmeyen ifade")


def compile_program(text):
    if len(text) > MAX_CHARS or text.count("\n") > MAX_LINES:
        raise ProgramError("Program cok uzun")
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        raise ProgramError(f"Soz dizimi hatasi (satir {e.lineno})")
    except Exception:
        raise ProgramError("Program ayristirilamadi")
    if not tree.body:
        raise ProgramError("Program bos")
    _Validator(tree).run()
    return tree


# --------------------------------------------------------------------------------------
# Calistirma
# --------------------------------------------------------------------------------------
class ProgramRunner:
    """Programi kare kare calistirir; step() her karede bir 'niyet' sozlugu dondurur.

    Canli takip icin (talimat kutusu) su durumlari tutar:
        line        su an calisan satir (1 tabanli; 0 = yok)
        progress    calisan komutun tamamlanma orani (0..1) ya da None
        done_lines  biten ifadelerin satirlari (dongu her turda kendi govdesini sifirlar)
        warn_lines  sorun cikan satirlar (engel, calisma zamani hatasi)
        loop_iter   dongu satiri -> (tur, toplam | None)
        finished    program sonuna kadar calisti mi
    """

    def __init__(self, text, robot):
        self.tree = compile_program(text)      # ProgramError firlatabilir
        self.robot = robot
        self.nlines = len(text.split("\n"))
        self.line = 0
        self.done = False
        self.finished = False
        self.error = ""
        self.notes = []
        self.progress = None
        self.done_lines = set()
        self.warn_lines = set()
        self.loop_iter = {}
        self.funcs = {s.name: s for s in self.tree.body if isinstance(s, ast.FunctionDef)}
        self._budget = STATEMENT_BUDGET
        self._since = 0
        self._depth = 0
        self._gen = self._block(self.tree.body, {})
        self._started = False

    # -- bildirimler
    def note(self, msg):
        self.notes.append(f"satir {self.line}: {msg}")
        self.warn_lines.add(self.line)

    def say(self, msg):
        self.notes.append(str(msg))

    # -- yorumlayici
    def _block(self, stmts, env):
        for s in stmts:
            self.line = s.lineno
            self._budget -= 1
            if self._budget < 0:
                raise ProgramError("Program cok uzun (ifade siniri asildi)")
            self._since += 1
            if self._since >= SLICE:
                self._since = 0
                yield {}
            yield from self._stmt(s, env)
            self.done_lines.add(s.lineno)

    def _stmt(self, s, env):
        if isinstance(s, ast.Expr):
            self.progress = 0.0
            yield from self._eval(s.value, env)
            self.progress = None
        elif isinstance(s, ast.Assign):
            env[s.targets[0].id] = yield from self._eval(s.value, env)
        elif isinstance(s, ast.AugAssign):
            name = s.target.id
            if name not in env:
                raise ProgramError(f"tanimsiz degisken '{name}'")
            r = yield from self._eval(s.value, env)
            try:
                env[name] = _BIN[type(s.op)](_arith(env[name]), _arith(r))
            except (ZeroDivisionError, OverflowError, ValueError):
                raise ProgramError("gecersiz islem (sifira bolme?)")
        elif isinstance(s, ast.If):
            c = yield from self._eval(s.test, env)
            if c:
                yield from self._block(s.body, env)
            elif s.orelse:
                yield from self._block(s.orelse, env)
                self.done_lines.add(_else_id(s))
        elif isinstance(s, ast.While):
            body = _body_lines(s.body)
            n = 0
            while True:
                self.line = s.lineno
                c = yield from self._eval(s.test, env)
                if not c:
                    break
                n += 1
                self.done_lines -= body
                self.loop_iter[s.lineno] = (n, None)
                try:
                    yield from self._block(s.body, env)
                except _Break:
                    break
                except _Continue:
                    continue
        elif isinstance(s, ast.For):
            vals = []
            for a in s.iter.args:
                v = yield from self._eval(a, env)
                f = _n(v)
                if f != int(f):
                    raise ProgramError("range(...) tam sayi ister")
                vals.append(int(f))
            try:
                rng = range(*vals)
            except ValueError:
                raise ProgramError("range(...) gecersiz")
            if len(rng) > MAX_LOOP:
                raise ProgramError(f"range(...) en fazla {MAX_LOOP} tur olabilir")
            body = _body_lines(s.body)
            total = len(rng)
            for i, v in enumerate(rng):
                self.done_lines -= body
                self.loop_iter[s.lineno] = (i + 1, total)
                env[s.target.id] = v
                try:
                    yield from self._block(s.body, env)
                except _Break:
                    break
                except _Continue:
                    continue
        elif isinstance(s, ast.Break):
            raise _Break()
        elif isinstance(s, ast.Continue):
            raise _Continue()
        elif isinstance(s, ast.Return):
            v = 0.0
            if s.value is not None:
                v = yield from self._eval(s.value, env)
            raise _Return(v)
        # Pass, FunctionDef: bir sey yapma (fonksiyonlar baslangicta kaydedildi)

    def _eval(self, n, env):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in env:
                return env[n.id]
            raise ProgramError(f"tanimsiz degisken '{n.id}'")
        if isinstance(n, ast.UnaryOp):
            v = yield from self._eval(n.operand, env)
            if isinstance(n.op, ast.Not):
                return not v
            v = _arith(v)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a = yield from self._eval(n.left, env)
            b = yield from self._eval(n.right, env)
            try:
                return _BIN[type(n.op)](_arith(a), _arith(b))
            except (ZeroDivisionError, OverflowError, ValueError):
                raise ProgramError("gecersiz islem (sifira bolme?)")
        if isinstance(n, ast.BoolOp):
            is_and = isinstance(n.op, ast.And)
            v = True if is_and else False
            for x in n.values:
                v = yield from self._eval(x, env)
                if (not v) if is_and else v:
                    return v
            return v
        if isinstance(n, ast.Compare):
            left = yield from self._eval(n.left, env)
            for op, c in zip(n.ops, n.comparators):
                right = yield from self._eval(c, env)
                try:
                    ok = _CMP[type(op)](left, right)
                except TypeError:
                    raise ProgramError("karsilastirma yapilamadi")
                if not ok:
                    return False
                left = right
            return True
        if isinstance(n, ast.Call):
            result = yield from self._call(n, env)
            return result
        raise ProgramError("desteklenmeyen ifade")

    def _call(self, n, env):
        name = n.func.id
        args = []
        for a in n.args:
            v = yield from self._eval(a, env)
            args.append(v)
        if name in self.funcs:
            result = yield from self._call_user(name, args)
            return result
        kind, _, _, fn = PRIMS[name]
        if kind == "pure":
            try:
                return fn(*args)
            except (ValueError, OverflowError, ZeroDivisionError, TypeError):
                raise ProgramError(f"{name}() icin gecersiz arguman")
        if kind == "fn":
            return fn(self, *args)
        result = yield from fn(self, *args)
        return result

    def _call_user(self, name, args):
        fn = self.funcs[name]
        if self._depth >= CALL_DEPTH:
            raise ProgramError("fonksiyon cagrilari cok derin")
        env = {a.arg: v for a, v in zip(fn.args.args, args)}
        saved = self.line
        self._depth += 1
        result = 0.0
        try:
            yield from self._block(fn.body, env)
        except _Return as r:
            result = r.value
        finally:
            self._depth -= 1
        self.line = saved
        return result

    # -- ana dongu arayuzu
    def step(self, feedback=None):
        if self.done:
            return {}
        try:
            if not self._started:
                self._started = True
                intent = next(self._gen)
            else:
                intent = self._gen.send(feedback)
        except StopIteration:
            self.done = self.finished = True
            self.line, self.progress = 0, None
            return {}
        except ProgramError as e:
            msg = str(e)
            self.done = True
            self.error = msg if msg.startswith("Satir") else f"Satir {self.line}: {msg}"
            self.warn_lines.add(self.line)
            return {}
        except Exception as e:      # beklenmeyen: programi guvenle durdur
            self.done = True
            self.error = f"Satir {self.line}: calisma hatasi ({type(e).__name__})"
            self.warn_lines.add(self.line)
            return {}
        p = intent.pop("progress", None)
        if p is not None:
            self.progress = max(0.0, min(1.0, p))
        return intent

    def stop(self):
        self.done = True
        self._gen.close()


# --------------------------------------------------------------------------------------
# Kod -> insan-okur talimatlar (deterministik; LLM kullanilmaz)
# --------------------------------------------------------------------------------------
_OPP_NAME = {"move_forward": "move_backward", "move_backward": "move_forward",
             "move_left": "move_right", "move_right": "move_left",
             "turn_left": "turn_right", "turn_right": "turn_left",
             "look_up": "look_down", "look_down": "look_up"}
_TXT = {
    "move_forward": "{0} m ileri git",
    "move_backward": "{0} m geri git",
    "move_left": "{0} m sola kay",
    "move_right": "{0} m saga kay",
    "turn_left": "Sola {0} derece don",
    "turn_right": "Saga {0} derece don",
    "look_up": "{0} derece yukari bak",
    "look_down": "{0} derece asagi bak",
    "set_pitch": "Kamera egimini {0} dereceye getir",
    "move_until_blocked": "Engele kadar ileri git",
    "scan": "Etrafi tara (360 derece don, haritayi guncelle)",
    "explore": "Odayi kesfet (bilinmeyen yer kalmayana dek gez)",
    "goto": "({0}, {1}) noktasina git",
    "face": "({0}, {1}) noktasina don",
    "find": "{0} nesnesini bul (gerekirse kesfet)",
    "goto_object": "{0} nesnesinin yanina git",
    "aim": "{0} nesnesine nisan al",
    "pick_up": "{0} nesnesini bul ve al",
    "put_on": "Eldekini {0} ustune koy",
    "interact": "Nisangahtaki nesneyle etkilesim (al / koy / ac-kapat)",
    "drop": "Eldeki nesneyi birak",
    "wait": "{0} sn bekle",
    "say": "Soyle: {0}",
}
_OPSYM = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


def _unparse(n):
    try:
        return ast.unparse(n)
    except Exception:
        return "?"


def _lit(n):
    try:
        return ast.literal_eval(n)
    except Exception:
        return None


def _arg_text(a):
    v = _lit(a)
    if isinstance(v, str):
        return v
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return fmt_num(v)
    return _unparse(a)


def _say_call(call):
    name = call.func.id
    texts = [_arg_text(a) for a in call.args]
    v = _lit(call.args[0]) if call.args else None
    if (name in _OPP_NAME and isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0):
        name, texts = _OPP_NAME[name], [fmt_num(-v)]     # move_forward(-1) = 1 m geri
    tpl = _TXT.get(name)
    if tpl:
        try:
            return tpl.format(*texts)
        except IndexError:
            pass
    return ("" if name in PRIMS else "Cagir: ") + f"{name}({', '.join(texts)})"


def explain_program(tree):
    """AST -> [{"line", "depth", "kind": "loop"|"block"|"cmd", "text", "body": set(satir)}]."""
    items = []

    def add(line, depth, kind, text, body=()):
        items.append(dict(line=line, depth=depth, kind=kind, text=text, body=set(body)))

    def walk(stmts, depth):
        for s in stmts:
            ln = s.lineno
            if isinstance(s, ast.For):
                it = s.iter
                v = _lit(it.args[0]) if len(it.args) == 1 else None
                if s.target.id == "_" and isinstance(v, (int, float)) and not isinstance(v, bool):
                    text = f"{fmt_num(v)} kez tekrarla:" if v else "0 kez tekrarla (atlanir):"
                else:
                    text = f"{s.target.id} icin range({', '.join(_arg_text(a) for a in it.args)}) tekrarla:"
                add(ln, depth, "loop", text, _body_lines(s.body))
                walk(s.body, depth + 1)
            elif isinstance(s, ast.While):
                add(ln, depth, "loop", f"Sart saglandikca tekrarla: {_unparse(s.test)}",
                    _body_lines(s.body))
                walk(s.body, depth + 1)
            elif isinstance(s, ast.If):
                add(ln, depth, "block", f"Eger {_unparse(s.test)} ise:", _body_lines(s.body))
                walk(s.body, depth + 1)
                if s.orelse:
                    add(_else_id(s), depth, "block", "Aksi halde:", _body_lines(s.orelse))
                    walk(s.orelse, depth + 1)
            elif isinstance(s, ast.FunctionDef):
                params = ", ".join(a.arg for a in s.args.args)
                add(ln, depth, "block", f"Fonksiyon {s.name}({params}):", _body_lines(s.body))
                walk(s.body, depth + 1)
            elif isinstance(s, ast.Expr):
                add(ln, depth, "cmd", _say_call(s.value))
            elif isinstance(s, ast.Assign):
                add(ln, depth, "cmd", f"{s.targets[0].id} = {_unparse(s.value)}")
            elif isinstance(s, ast.AugAssign):
                add(ln, depth, "cmd", f"{s.target.id} {_OPSYM[type(s.op)]}= {_unparse(s.value)}")
            elif isinstance(s, ast.Return):
                add(ln, depth, "cmd", "Don" + (f": {_unparse(s.value)}" if s.value else ""))
            elif isinstance(s, ast.Break):
                add(ln, depth, "cmd", "Donguden cik")
            elif isinstance(s, ast.Continue):
                add(ln, depth, "cmd", "Sonraki tura gec")

    walk(tree.body, 0)
    return items
