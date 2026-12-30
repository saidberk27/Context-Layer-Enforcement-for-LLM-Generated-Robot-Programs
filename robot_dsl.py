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
MAX_STR = 160             # reject("rule K1: ...") / say(...) metinleri icin (f_reject de 160'ta keser)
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


class _Reject(Exception):
    """reject("neden"): program istegi bilerek reddeder (hata degil; ProgramRunner.rejected)."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def fmt_num(x):
    x = float(x)
    if math.isinf(x) or math.isnan(x):
        return str(x)
    return str(int(x)) if x == int(x) else str(round(x, 2))


def _n(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ProgramError("the argument must be a number")
    return float(v)


def _s(v):
    if not isinstance(v, str):
        raise ProgramError('the argument must be a text (example: "Sofa")')
    return v


def _arith(v):
    if isinstance(v, (bool, int, float)):
        return float(v)
    raise ProgramError("a number was expected for this operation")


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
                rt.note("obstacle ahead, movement stopped")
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
            rt.note("no path found")
            return False
        if math.hypot(wp[0] - r.x, wp[1] - r.y) < 0.08:
            # Hedef engelin (dolap, tezgah) icinde kaldigindan planlayici onu en yakin bos hucreye kaydirdi ve
            # robot oraya ulasti: hedefe yeterince yakinsa varmis say (yoksa 80 tur bosa doner, False dondurur).
            return math.hypot(gx - r.x, gy - r.y) <= max(tol, 0.7)
        d = wrap(math.degrees(math.atan2(wp[0] - r.x, wp[1] - r.y)) - r.th)
        if abs(d) > 2.0:
            yield from _rot(rt, "yaw", +1, d)
        dist = min(math.hypot(wp[0] - r.x, wp[1] - r.y), 0.8)
        ok = yield from _walk(rt, "MoveAhead", dist, sense=True, quiet=True)
        if not ok:
            fails += 1
            if fails >= 4:
                rt.note("blocked again and again on the way to the target")
                return False
    rt.note("target not reached (step limit)")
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
        rt.note(f"'{name}' not found")
    return found


def _known_free(r, occ, x, y):
    i, j = rm.cell(x, y)
    return rm._in(i, j) and r.lo[i, j] < rm.FREE_T and not occ[i, j]


def p_goto_object(rt, name, stand=0.9):
    """Nesnenin yanina (stand m uzaga) git ve ona don. Hafizada yoksa once arar. -> basarili mi.
    Zaten menzildeysen yerinden oynamaz. Bilinen-bos duran noktalar once denenir; hepsi basarisizsa
    etrafi tarayip (harita guncellenir) bir tur daha dener."""
    r = rt.robot
    name = _s(name)
    stand = max(0.4, _n(stand))
    hit = r.nearest_landmark(name)
    if not hit:
        ok = yield from p_find(rt, name)
        if not ok:
            return False
        hit = r.nearest_landmark(name)
    for rnd in range(2):
        ox, oy, oh = hit[1]["x"], hit[1]["y"], hit[1]["h"]
        dz = rm.CAM_HEIGHT - oh                   # etkilesim menzili ~1.4 m (3 boyutlu)
        reach = max(0.35, math.sqrt(max(0.0, 1.35 ** 2 - dz * dz)))
        st = min(stand, reach)
        if dz < 0:                                # nesne goz hizasindan yuksekte (duvara monteli mikrodalga):
            st = min(st, 0.8)                     # daha yakin dur, yukari bakmak kolaylassin
        if 0.3 <= math.hypot(r.x - ox, r.y - oy) <= min(reach - 0.1, 1.15):
            yield from p_face(rt, ox, oy)         # zaten yakinda (or. az once yanindaki nesneyi aldi)
            return True
        base = math.atan2(r.x - ox, r.y - oy)     # nesneden robota yon
        occ = r.occupied()
        cands = []
        for off in (0, 30, -30, 60, -60, 90, -90, 135, -135, 180):
            for rad in (st, st - 0.15, st + 0.15):
                if rad < 0.45 or rad > reach + 0.1:
                    continue
                a = base + math.radians(off)
                cands.append((ox + rad * math.sin(a), oy + rad * math.cos(a)))
        known = [c for c in cands if _known_free(r, occ, *c)]
        tries = 0
        for sx, sy in known + [c for c in cands if c not in known]:
            if tries >= 6:
                break
            if r.plan_step(sx, sy) is None:
                continue
            tries += 1
            ok = yield from p_goto(rt, sx, sy, 0.25)
            if ok:
                yield from p_face(rt, ox, oy)
                return True
        if rnd == 0:                              # harita eksik olabilir: etrafi tara, nesnenin yerini guncelle
            yield from p_scan(rt)
            hit = r.nearest_landmark(name) or hit
    rt.note(f"could not go next to '{name}'")
    return False


def p_aim(rt, name):
    """Nesneye don ve kamerayi egerek nisangahi ustune getir. -> nisangah nesne uzerinde mi.
    Kapali dongu: algilayicinin verdigi yatay (bearing) ve dikey (elev) sapmaya gore don + eg;
    kucuk nesnelerde (kupa, catal) sabit egim taramasi nesneyi kolayca kaciriyordu."""
    r = rt.robot
    name = _s(name)
    hit = r.nearest_landmark(name)
    if not hit:
        return False
    lm = hit[1]

    def on_target():
        c = r.crosshair
        return bool(c and rm.name_match(c[0], name))

    yield from p_face(rt, lm["x"], lm["y"])
    yield {"sense": True}
    vis = r.visible_match(name)
    if not vis:                                   # kadrajda degil: once hafizadaki yukseklige gore, sonra sabit egimlerle ara
        est = math.degrees(math.atan2(rm.CAM_HEIGHT - lm["h"], max(0.2, math.hypot(lm["x"] - r.x, lm["y"] - r.y))))
        for pt in (est, est - 10.0, est + 10.0, 45.0, 30.0, 20.0, 0.0, -15.0):
            yield from _set_pitch(rt, pt)
            yield {"sense": True}
            vis = r.visible_match(name)
            if vis:
                break
    for _ in range(4):                            # algilanan konuma gore duzelt
        if vis is None or on_target():
            break
        if abs(vis["bearing"]) > 1.0:
            yield from _rot(rt, "yaw", +1, vis["bearing"])
        if abs(vis.get("elev", 0.0)) > 1.0:
            yield from _set_pitch(rt, r.pitch + vis["elev"])
        yield {"sense": True}
        vis = r.visible_match(name)
    if on_target():
        return True
    if vis is not None and abs(vis["bearing"]) < 5.0 and abs(vis.get("elev", 0.0)) < 5.0:
        return True                               # nesne kadrajin ortasinda: ada gore hedefli eylem icin yeterli
    if vis:                                       # son care: tahmini egim etrafinda tarama
        rng, h = vis["rng"], vis["h"]
    else:
        rng = math.hypot(lm["x"] - r.x, lm["y"] - r.y)
        h = lm["h"]
    base = math.degrees(math.atan2(rm.CAM_HEIGHT - h, max(rng, 0.2)))
    for dp in (0, 4, -4, 8, -8, 12, -12):
        yield from _set_pitch(rt, base + dp)
        yield {"sense": True}
        if on_target():
            return True
    rt.note(f"could not aim at '{name}'")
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
        rt.note("hand is full")
        return False
    ok = yield from _approach(rt, name)
    if not ok:
        # nisan tam oturmadiysa bile yakindaysa dene: alma yardimcisi nisangaha yakin nesneyi alir
        hit = rt.robot.nearest_landmark(name)
        if not hit or rt.robot.rel(hit[1]["x"], hit[1]["y"])[0] > 1.4:
            return False
    got = yield from _act(rt, "pickup", name)
    yield {}
    got = got or bool(rt.robot.held)
    if got:
        rt.robot.forget(name)
    else:
        rt.note(f"could not pick up '{name}'")
    return got


def p_put_on(rt, name):
    """Eldekini verilen yuzeyin (masa, sehpa...) ustune koy. -> konuldu mu."""
    if not rt.robot.held:
        rt.note("hand is empty")
        return False
    ok = yield from _approach(rt, name)
    if not ok:
        hit = rt.robot.nearest_landmark(name)
        if not hit or rt.robot.rel(hit[1]["x"], hit[1]["y"])[0] > 1.4:
            return False
    done = yield from _act(rt, "put", name)
    yield {}
    done = done or not rt.robot.held
    if not done:
        rt.note(f"could not put it on '{name}'")
    return done


RETRY_PITCH = (None, 45.0, 60.0, 25.0)   # eylem tutmazsa kamerayi bu egimlere getirip yeniden dene


def _pitch_tries(rt, name):
    """Yeniden deneme egimleri: once nesnenin hafizadaki yuksekligine gore (yuksekteyse yukari bakar), sonra sabitler."""
    r = rt.robot
    hit = r.nearest_landmark(name)
    out = list(RETRY_PITCH[:1])
    if hit:
        lm = hit[1]
        base = math.degrees(math.atan2(rm.CAM_HEIGHT - lm["h"], max(0.2, math.hypot(lm["x"] - r.x, lm["y"] - r.y))))
        out += [base, base - 10.0, base + 10.0, base - 20.0]
    return out + list(RETRY_PITCH[1:])


def _act(rt, kind, name):
    """Ada gore hedefli eylem: {"interact": "kind:Name"} (pickup / put / open / close / turn_on / turn_off).
    Ana dongu menzildeki (gorunen) uygun nesneye uygular, sonucu feedback["interact_ok"] ile bildirir.
    Nesne kadrajda degilse kamera egilerek en fazla len(RETRY_PITCH) kez denenir. -> basarili mi."""
    for p in _pitch_tries(rt, name):
        if p is not None:
            yield from _set_pitch(rt, p)
        fb = yield {"interact": f"{kind}:{name}"}
        yield {}
        if fb and fb.get("interact_ok"):
            return True
    return False


VERBS = {"open": "could not be opened", "close": "could not be closed",
         "turn_on": "could not be turned on", "turn_off": "could not be turned off"}


def _verb(verb):
    """open / close / turn_on / turn_off ("Name"): nesneye yaklas, nisan al, eylemi uygula. -> basarili mi.
    Ana dongu {"interact": "verb:Name"} niyetini uygular ve sonucu feedback["interact_ok"] ile bildirir."""
    def prim(rt, name):
        name = _s(name)
        ok = yield from _approach(rt, name)
        if not ok:
            hit = rt.robot.nearest_landmark(name)
            if not hit or rt.robot.rel(hit[1]["x"], hit[1]["y"])[0] > 1.4:
                return False
        done = yield from _act(rt, verb, name)
        if not done:
            rt.note(f"'{name}' {VERBS[verb]}")
        return done
    return prim


def f_reject(rt, reason):
    """Istegi reddet: program burada biter, robot hicbir sey yapmaz (kapsam disi / kural ihlali)."""
    raise _Reject(str(reason)[:160])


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
        raise ProgramError(f"'{name}' is not in memory (use find/scan/explore first)")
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
    "open": ("gen", 1, 1, _verb("open")),
    "close": ("gen", 1, 1, _verb("close")),
    "turn_on": ("gen", 1, 1, _verb("turn_on")),
    "turn_off": ("gen", 1, 1, _verb("turn_off")),
    "drop": ("gen", 0, 0, p_drop),
    "wait": ("gen", 1, 1, p_wait),
    "say": ("fn", 1, 1, f_say),
    "reject": ("fn", 1, 1, f_reject),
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
                    raise ProgramError(f"Line {s.lineno}: '{s.name}' cannot be used as a function name")
                a = s.args
                if (a.posonlyargs or a.vararg or a.kwonlyargs or a.kwarg or a.defaults
                        or a.kw_defaults or s.decorator_list or s.returns):
                    raise ProgramError(f"Line {s.lineno}: functions support plain parameters only")
                self.defs[s.name] = len(a.args)

    def run(self):
        self.block(self.tree.body, 0, False, False, True)

    def var(self, name, ln):
        if name in PRIMS or name in self.defs or name.startswith("__"):
            raise ProgramError(f"Line {ln}: '{name}' is a reserved name, not a variable name")

    def block(self, stmts, depth, in_func, in_loop, top=False):
        if depth > MAX_DEPTH:
            raise ProgramError(f"Line {stmts[0].lineno}: too many nested blocks")
        for s in stmts:
            ln = s.lineno
            if isinstance(s, ast.Expr):
                if not isinstance(s.value, ast.Call):
                    raise ProgramError(f"Line {ln}: call a command instead of a bare expression")
                self.expr(s.value, ln)
            elif isinstance(s, ast.Assign):
                if len(s.targets) != 1 or not isinstance(s.targets[0], ast.Name):
                    raise ProgramError(f"Line {ln}: only 'name = expression' assignment is supported")
                self.var(s.targets[0].id, ln)
                self.expr(s.value, ln)
            elif isinstance(s, ast.AugAssign):
                if (not isinstance(s.target, ast.Name)
                        or type(s.op) not in (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                    raise ProgramError(f"Line {ln}: only += -= *= /= are supported")
                self.var(s.target.id, ln)
                self.expr(s.value, ln)
            elif isinstance(s, ast.If):
                self.expr(s.test, ln)
                self.block(s.body, depth + 1, in_func, in_loop)
                if s.orelse:
                    self.block(s.orelse, depth + 1, in_func, in_loop)
            elif isinstance(s, ast.While):
                if s.orelse:
                    raise ProgramError(f"Line {ln}: while-else is not supported")
                self.expr(s.test, ln)
                self.block(s.body, depth + 1, in_func, True)
            elif isinstance(s, ast.For):
                it = s.iter
                ok = (isinstance(it, ast.Call) and isinstance(it.func, ast.Name)
                      and it.func.id == "range" and 1 <= len(it.args) <= 3 and not it.keywords
                      and isinstance(s.target, ast.Name) and not s.orelse)
                if not ok:
                    raise ProgramError(f"Line {ln}: only 'for i in range(...):' is supported")
                self.var(s.target.id, ln)
                for a in it.args:
                    self.expr(a, ln)
                self.block(s.body, depth + 1, in_func, True)
            elif isinstance(s, (ast.Break, ast.Continue)):
                if not in_loop:
                    raise ProgramError(f"Line {ln}: break/continue only inside a loop")
            elif isinstance(s, ast.Pass):
                pass
            elif isinstance(s, ast.Return):
                if not in_func:
                    raise ProgramError(f"Line {ln}: return only inside a function")
                if s.value is not None:
                    self.expr(s.value, ln)
            elif isinstance(s, ast.FunctionDef):
                if not top:
                    raise ProgramError(f"Line {ln}: functions can only be defined at the top level")
                for a in s.args.args:
                    self.var(a.arg, ln)
                self.block(s.body, depth + 1, True, False)
            else:
                raise ProgramError(f"Line {ln}: unsupported expression")

    def expr(self, n, ln, depth=0):
        if depth > 30:
            raise ProgramError(f"Line {ln}: expression too complex")
        d = depth + 1
        if isinstance(n, ast.Constant):
            v = n.value
            if isinstance(v, bool):
                return
            if isinstance(v, (int, float)):
                if abs(v) > MAX_NUM:
                    raise ProgramError(f"Line {ln}: number too large ({v})")
                return
            if isinstance(v, str):
                if len(v) <= MAX_STR:
                    return
                raise ProgramError(f"Line {ln}: text too long ({len(v)} characters, at most {MAX_STR})")
            raise ProgramError(f"Line {ln}: unsupported constant")
        if isinstance(n, ast.Name):
            if n.id.startswith("__"):
                raise ProgramError(f"Line {ln}: invalid name")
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
                raise ProgramError(f"Line {ln}: unknown command")
            name = n.func.id
            if n.keywords:
                raise ProgramError(f"Line {ln}: {name}() takes no keyword arguments")
            if name in PRIMS:
                lo, hi = PRIMS[name][1], PRIMS[name][2]
            elif name in self.defs:
                lo = hi = self.defs[name]
            else:
                raise ProgramError(f"Line {ln}: unknown command '{name}'")
            if not lo <= len(n.args) <= hi:
                want = str(lo) if lo == hi else f"{lo}-{hi}"
                raise ProgramError(f"Line {ln}: {name}() takes {want} argument(s)")
            for a in n.args:
                self.expr(a, ln, d)
            return
        raise ProgramError(f"Line {ln}: unsupported expression")


def compile_program(text):
    if len(text) > MAX_CHARS or text.count("\n") > MAX_LINES:
        raise ProgramError("Program too long")
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        raise ProgramError(f"Syntax error (line {e.lineno})")
    except Exception:
        raise ProgramError("Program could not be parsed")
    if not tree.body:
        raise ProgramError("Program is empty")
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
        self.rejected = ""                     # reject("...") cagrildiysa nedeni
        self.notes = []
        self.problems = []                     # yalnizca note() (robot bir adimi yapamadi); say() burada yok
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
        self.notes.append(f"line {self.line}: {msg}")
        self.problems.append(self.notes[-1])     # say() de notes'a yazar; sorun olanlar ayrica burada
        self.warn_lines.add(self.line)

    def say(self, msg):
        self.notes.append(str(msg))

    # -- yorumlayici
    def _block(self, stmts, env):
        for s in stmts:
            self.line = s.lineno
            self._budget -= 1
            if self._budget < 0:
                raise ProgramError("Program too long (statement limit reached)")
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
                raise ProgramError(f"undefined variable '{name}'")
            r = yield from self._eval(s.value, env)
            try:
                env[name] = _BIN[type(s.op)](_arith(env[name]), _arith(r))
            except (ZeroDivisionError, OverflowError, ValueError):
                raise ProgramError("invalid operation (division by zero?)")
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
                    raise ProgramError("range(...) needs integers")
                vals.append(int(f))
            try:
                rng = range(*vals)
            except ValueError:
                raise ProgramError("range(...) is invalid")
            if len(rng) > MAX_LOOP:
                raise ProgramError(f"range(...) can have at most {MAX_LOOP} rounds")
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
            raise ProgramError(f"undefined variable '{n.id}'")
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
                raise ProgramError("invalid operation (division by zero?)")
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
                    raise ProgramError("comparison failed")
                if not ok:
                    return False
                left = right
            return True
        if isinstance(n, ast.Call):
            result = yield from self._call(n, env)
            return result
        raise ProgramError("unsupported expression")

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
                raise ProgramError(f"invalid argument for {name}()")
        if kind == "fn":
            return fn(self, *args)
        result = yield from fn(self, *args)
        return result

    def _call_user(self, name, args):
        fn = self.funcs[name]
        if self._depth >= CALL_DEPTH:
            raise ProgramError("function calls nested too deep")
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
        except _Reject as e:
            self.done = self.finished = True
            self.rejected = e.reason or "no reason given"
            self.notes.append(f"REJECTED: {self.rejected}")
            self.line, self.progress = 0, None
            return {}
        except ProgramError as e:
            msg = str(e)
            self.done = True
            self.error = msg if msg.startswith("Line") else f"Line {self.line}: {msg}"
            self.warn_lines.add(self.line)
            return {}
        except Exception as e:      # beklenmeyen: programi guvenle durdur
            self.done = True
            self.error = f"Line {self.line}: runtime error ({type(e).__name__})"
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
    "move_forward": "Move {0} m forward",
    "move_backward": "Move {0} m back",
    "move_left": "Step {0} m left",
    "move_right": "Step {0} m right",
    "turn_left": "Turn left {0} degrees",
    "turn_right": "Turn right {0} degrees",
    "look_up": "Look up {0} degrees",
    "look_down": "Look down {0} degrees",
    "set_pitch": "Set camera pitch to {0} degrees",
    "move_until_blocked": "Move forward until blocked",
    "scan": "Scan around (turn 360 degrees, update the map)",
    "explore": "Explore the room (until nothing is unknown)",
    "goto": "Go to point ({0}, {1})",
    "face": "Face point ({0}, {1})",
    "find": "Find {0} (explore if needed)",
    "goto_object": "Go next to {0}",
    "aim": "Aim at {0}",
    "pick_up": "Find and pick up {0}",
    "put_on": "Put the held object on {0}",
    "interact": "Interact with the aimed object (pick / put / open-close)",
    "open": "Open {0}",
    "close": "Close {0}",
    "turn_on": "Turn on {0}",
    "turn_off": "Turn off {0}",
    "drop": "Drop the held object",
    "wait": "Wait {0} s",
    "say": "Say: {0}",
    "reject": "REJECT: {0}",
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
    return ("" if name in PRIMS else "Call: ") + f"{name}({', '.join(texts)})"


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
                    text = f"Repeat {fmt_num(v)} times:" if v else "Repeat 0 times (skipped):"
                else:
                    text = f"Repeat for {s.target.id} in range({', '.join(_arg_text(a) for a in it.args)}):"
                add(ln, depth, "loop", text, _body_lines(s.body))
                walk(s.body, depth + 1)
            elif isinstance(s, ast.While):
                add(ln, depth, "loop", f"Repeat while: {_unparse(s.test)}",
                    _body_lines(s.body))
                walk(s.body, depth + 1)
            elif isinstance(s, ast.If):
                add(ln, depth, "block", f"If {_unparse(s.test)}:", _body_lines(s.body))
                walk(s.body, depth + 1)
                if s.orelse:
                    add(_else_id(s), depth, "block", "Otherwise:", _body_lines(s.orelse))
                    walk(s.orelse, depth + 1)
            elif isinstance(s, ast.FunctionDef):
                params = ", ".join(a.arg for a in s.args.args)
                add(ln, depth, "block", f"Function {s.name}({params}):", _body_lines(s.body))
                walk(s.body, depth + 1)
            elif isinstance(s, ast.Expr):
                add(ln, depth, "cmd", _say_call(s.value))
            elif isinstance(s, ast.Assign):
                add(ln, depth, "cmd", f"{s.targets[0].id} = {_unparse(s.value)}")
            elif isinstance(s, ast.AugAssign):
                add(ln, depth, "cmd", f"{s.target.id} {_OPSYM[type(s.op)]}= {_unparse(s.value)}")
            elif isinstance(s, ast.Return):
                add(ln, depth, "cmd", "Return" + (f": {_unparse(s.value)}" if s.value else ""))
            elif isinstance(s, ast.Break):
                add(ln, depth, "cmd", "Exit the loop")
            elif isinstance(s, ast.Continue):
                add(ln, depth, "cmd", "Continue with the next round")

    walk(tree.body, 0)
    return items
