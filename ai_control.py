"""AI modu: prompt kutusu, prompt -> program uretimi ve programi robotta calistirma.

Akis
    prompt (kutuya yazilir)  --generate_program()-->  program metni  --ProgramRunner-->  robot hareketi

Program dili (guvenli: eval/exec YOK; metin ast ile dogrulanir, sadece asagidakilere izin verilir):
    move_forward(m)  move_backward(m)  move_left(m)  move_right(m)     # metre
    turn_left(deg)   turn_right(deg)   look_up(deg)   look_down(deg)    # derece
    interact()       # nisangahtaki nesneyi al / koy / ac-kapat (F tusu gibi)
    drop()           # eldekini birak (G tusu gibi)
    wait(sn)
    for _ in range(n):   # n <= 100, en fazla 3 ic ice
        ...

Calistirma modeli: ProgramRunner bir "niyet" (intent) uretecidir. Ana dongu her karede step() cagirir,
donen sozlugu klavye girdisi gibi uygular:
    {"moves": [(ai2thor_action, metre)], "yaw": derece, "pitch": derece, "interact": "primary"|"drop"}
Ana dongu hareket engellendiyse step({"blocked": True}) ile bildirir.

Prompt -> program uretimi su an KURAL TABANLI (Turkce/Ingilizce basit komutlar). Serbest metin icin
generate_program() icine bir LLM cagrisi baglanacak; cikti ayni program dilinde olmak zorunda.
"""
import ast
import re
import time

import pygame

AI_MOVE_STEP = 0.10       # metre / kare
AI_TURN_STEP = 4.0        # derece / kare
MAX_LOOP = 100            # range(n) icin en buyuk n
MAX_NESTING = 3           # ic ice for sayisi
STATEMENT_BUDGET = 5000   # bir programda calistirilabilecek en fazla ifade sayisi
MAX_ARG = 1000

OPPOSITE = {"MoveAhead": "MoveBack", "MoveBack": "MoveAhead",
            "MoveLeft": "MoveRight", "MoveRight": "MoveLeft"}


class ProgramError(Exception):
    pass


# --------------------------------------------------------------------------------------
# Robot komutlari (uretecler: her yield = bir kare)
# --------------------------------------------------------------------------------------
def _move(action):
    def prim(meters):
        act, remaining = action, float(meters)
        if remaining < 0:
            act, remaining = OPPOSITE[action], -remaining
        while remaining > 1e-6:
            step = min(AI_MOVE_STEP, remaining)
            fb = yield {"moves": [(act, step)]}
            if fb and fb.get("blocked"):
                return "engel var, hareket durdu"
            remaining -= step
    return prim


def _rotate(key, sign):
    def prim(deg):
        d = float(deg)
        s = sign if d >= 0 else -sign
        remaining = abs(d)
        while remaining > 1e-6:
            step = min(AI_TURN_STEP, remaining)
            yield {key: s * step}
            remaining -= step
    return prim


def _interact():
    def prim():
        yield {"interact": "primary"}
        yield {}
    return prim


def _drop():
    def prim():
        yield {"interact": "drop"}
        yield {}
    return prim


def _wait():
    def prim(sec):
        end = time.time() + max(0.0, min(float(sec), 30.0))
        while time.time() < end:
            yield {}
    return prim


# isim -> (arguman sayisi, uretec fabrikasi)
PRIMS = {
    "move_forward": (1, _move("MoveAhead")),
    "move_backward": (1, _move("MoveBack")),
    "move_left": (1, _move("MoveLeft")),
    "move_right": (1, _move("MoveRight")),
    "turn_right": (1, _rotate("yaw", +1)),
    "turn_left": (1, _rotate("yaw", -1)),
    "look_down": (1, _rotate("pitch", +1)),   # ai2thor: pozitif horizon = asagi bak
    "look_up": (1, _rotate("pitch", -1)),
    "interact": (0, _interact()),
    "drop": (0, _drop()),
    "wait": (1, _wait()),
}


# --------------------------------------------------------------------------------------
# Dogrulama + calistirma
# --------------------------------------------------------------------------------------
def _num(node, lineno):
    try:
        v = ast.literal_eval(node)
    except Exception:
        raise ProgramError(f"Satir {lineno}: arguman bir sayi olmali")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ProgramError(f"Satir {lineno}: arguman bir sayi olmali")
    if abs(v) > MAX_ARG:
        raise ProgramError(f"Satir {lineno}: sayi cok buyuk ({v})")
    return v


def _check_call(call, lineno):
    if not isinstance(call.func, ast.Name) or call.func.id not in PRIMS:
        name = ast.unparse(call.func) if hasattr(ast, "unparse") else "?"
        raise ProgramError(f"Satir {lineno}: bilinmeyen komut '{name}'")
    nargs = PRIMS[call.func.id][0]
    if call.keywords or len(call.args) != nargs:
        raise ProgramError(f"Satir {lineno}: {call.func.id}() {nargs} arguman alir")
    for a in call.args:
        _num(a, lineno)


def _validate(stmts, depth):
    for s in stmts:
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            _check_call(s.value, s.lineno)
        elif isinstance(s, ast.For):
            it = s.iter
            ok = (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
                  and len(it.args) == 1 and not it.keywords and isinstance(s.target, ast.Name)
                  and not s.orelse)
            if not ok:
                raise ProgramError(f"Satir {s.lineno}: sadece 'for _ in range(n):' desteklenir")
            n = _num(it.args[0], s.lineno)
            if not isinstance(n, int) or not 0 <= n <= MAX_LOOP:
                raise ProgramError(f"Satir {s.lineno}: range(n) icin 0 <= n <= {MAX_LOOP} olmali")
            if depth + 1 >= MAX_NESTING:
                raise ProgramError(f"Satir {s.lineno}: en fazla {MAX_NESTING} ic ice dongu")
            _validate(s.body, depth + 1)
        else:
            raise ProgramError(f"Satir {s.lineno}: desteklenmeyen ifade")


def compile_program(text):
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        raise ProgramError(f"Soz dizimi hatasi (satir {e.lineno})")
    if not tree.body:
        raise ProgramError("Program bos")
    _validate(tree.body, 0)
    return tree


class ProgramRunner:
    """Programi kare kare calistirir; step() her karede bir 'niyet' sozlugu dondurur."""

    def __init__(self, text):
        self.tree = compile_program(text)      # ProgramError firlatabilir
        self.nlines = len(text.split("\n"))
        self.line = 0                          # su an calisan satir (1 tabanli)
        self.done = False
        self.error = ""
        self.notes = []
        self._budget = STATEMENT_BUDGET
        self._gen = self._exec(self.tree.body)
        self._started = False

    def _exec(self, stmts):
        for s in stmts:
            self.line = s.lineno
            self._budget -= 1
            if self._budget < 0:
                raise ProgramError("Program cok uzun (ifade siniri asildi)")
            if isinstance(s, ast.Expr):
                name = s.value.func.id
                args = [_num(a, s.lineno) for a in s.value.args]
                note = yield from PRIMS[name][1](*args)
                if note:
                    self.notes.append(f"satir {s.lineno}: {note}")
            else:  # ast.For
                for _ in range(_num(s.iter.args[0], s.lineno)):
                    yield from self._exec(s.body)

    def step(self, feedback=None):
        if self.done:
            return {}
        try:
            if not self._started:
                self._started = True
                return next(self._gen)
            return self._gen.send(feedback)
        except StopIteration:
            self.done, self.line = True, 0
            return {}
        except ProgramError as e:
            self.done, self.error = True, str(e)
            return {}

    def stop(self):
        self.done = True
        self._gen.close()


# --------------------------------------------------------------------------------------
# Prompt -> program (kural tabanli; LLM buraya baglanacak)
# --------------------------------------------------------------------------------------
_TR = str.maketrans("ığüşöç", "igusoc")   # ı ğ ü ş ö ç
_REPEAT = re.compile(r"(\d+)\s*(?:kere|kez|defa|times)\b")
_SPLIT = re.compile(r"\s*(?:[,;]|(?<!\d)\.(?!\d)|\b(?:ve|sonra|ardindan|then|and)\b)\s*")
_NUM = re.compile(r"(\d+(?:[.,]\d+)?)")


def _fold(s):
    """Kucuk harfe cevir ve Turkce karakterleri ASCII'ye indir (I/İ tuzagina dikkat)."""
    return s.replace("İ", "i").replace("I", "ı").lower().translate(_TR)


def _fmt(x):
    x = float(x)
    return str(int(x)) if x == int(x) else str(round(x, 2))


def _parse_clause(c):
    """Tek bir komut cumlesi -> program satiri; anlasilamazsa None."""
    toks = re.findall(r"[a-z]+", c)

    def has(*prefixes):
        return any(t.startswith(p) for t in toks for p in prefixes)

    def is_(*words):
        return any(t in words for t in toks)

    m = _NUM.search(c)
    n = float(m.group(1).replace(",", ".")) if m else None

    if is_("bekle", "wait"):
        return f"wait({_fmt(n if n is not None else 1)})"
    if is_("birak", "drop"):
        return "drop()"
    if has("don", "cevir") or is_("turn", "rotate"):
        if n is not None:
            amt = n
        elif has("etraf", "cevre") or is_("tam", "tur"):
            amt = 360
        else:
            amt = 180 if has("geri", "arka") else 90
        return f"turn_{'left' if has('sol') else 'right'}({_fmt(amt)})"
    if has("bak") or is_("look"):
        if has("yukari") or is_("up"):
            return f"look_up({_fmt(n if n is not None else 20)})"
        if has("asagi") or is_("down"):
            return f"look_down({_fmt(n if n is not None else 20)})"
        return None
    if is_("al", "kap", "kaldir", "tut", "ac", "kapat", "koy", "ver", "pickup", "pick", "grab",
           "open", "close", "toggle", "use"):
        return "interact()"

    amt = n if n is not None else 1.0
    if is_("cm", "santim", "santimetre"):
        amt /= 100.0
    if has("geri", "arka") or is_("back", "backward"):
        return f"move_backward({_fmt(amt)})"
    if has("sag") or is_("right"):
        return f"move_right({_fmt(amt)})"
    if has("sol") or is_("left"):
        return f"move_left({_fmt(amt)})"
    if has("ileri", "gid") or is_("one", "duz", "git", "yuru", "forward", "ahead", "go", "walk", "move"):
        return f"move_forward({_fmt(amt)})"
    return None


def generate_program(prompt):
    """Prompt -> program metni (ProgramError: uretilemedi).

    '/' ile baslayan prompt ham program sayilir (ornek:  /move_forward(1); turn_right(90) ).
    LLM baglamak icin: bu fonksiyonun govdesini LLM cagrisiyla degistir, ciktiyi compile_program()
    zaten dogruladigi icin gecersiz/tehlikeli kod calismaz.
    """
    p = prompt.strip()
    if p.startswith("/"):
        return p[1:].strip().replace(";", "\n")

    folded = _fold(p)
    rep = None
    m = _REPEAT.search(folded)
    if m:
        rep = int(m.group(1))
        folded = folded[:m.start()] + " " + folded[m.end():]
    folded = re.sub(r"\btekrar\w*", " ", folded)

    lines, bad = [], []
    for c in (x.strip() for x in _SPLIT.split(folded)):
        if not c:
            continue
        cmd = _parse_clause(c)
        if cmd:
            lines.append(cmd)
        else:
            bad.append(c)
    if bad:
        raise ProgramError("Anlayamadim: " + "; ".join(f"'{b}'" for b in bad)
                           + "  (ham program icin '/' ile basla)")
    if not lines:
        raise ProgramError("Komut bulunamadi")
    if rep and rep > 1:
        lines = [f"for _ in range({rep}):"] + ["    " + ln for ln in lines]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Arayuz durumu
# --------------------------------------------------------------------------------------
class PromptBox:
    """Tek satirlik metin kutusu: imlec, silme, ok tuslari, gecmis (Up/Down)."""

    def __init__(self):
        self.text = ""
        self.cur = 0
        self.history = []
        self.hidx = None
        self.draft = ""

    def insert(self, s):
        s = "".join(ch for ch in s if ch.isprintable())
        if s:
            self.text = self.text[:self.cur] + s + self.text[self.cur:]
            self.cur += len(s)
            self.hidx = None

    def _set(self, s):
        self.text, self.cur = s, len(s)

    def on_key(self, e):
        """Duzenleme tuslarini isler. Enter'da girilen metni dondurur, aksi halde None."""
        k = e.key
        if k == pygame.K_BACKSPACE:
            if self.cur > 0:
                self.text = self.text[:self.cur - 1] + self.text[self.cur:]
                self.cur -= 1
        elif k == pygame.K_DELETE:
            self.text = self.text[:self.cur] + self.text[self.cur + 1:]
        elif k == pygame.K_LEFT:
            self.cur = max(0, self.cur - 1)
        elif k == pygame.K_RIGHT:
            self.cur = min(len(self.text), self.cur + 1)
        elif k == pygame.K_HOME:
            self.cur = 0
        elif k == pygame.K_END:
            self.cur = len(self.text)
        elif k == pygame.K_UP and self.history:
            if self.hidx is None:
                self.draft, self.hidx = self.text, len(self.history) - 1
            elif self.hidx > 0:
                self.hidx -= 1
            self._set(self.history[self.hidx])
        elif k == pygame.K_DOWN and self.hidx is not None:
            self.hidx += 1
            if self.hidx >= len(self.history):
                self.hidx = None
                self._set(self.draft)
            else:
                self._set(self.history[self.hidx])
        elif k in (pygame.K_RETURN, pygame.K_KP_ENTER):
            t = self.text.strip()
            self.text, self.cur, self.hidx = "", 0, None
            if t:
                if not self.history or self.history[-1] != t:
                    self.history.append(t)
                return t
        return None


class AIPanel:
    """AI modunun durumu: prompt kutusu, son program, calisan ProgramRunner, durum yazisi."""

    def __init__(self):
        self.box = PromptBox()
        self.runner = None
        self.program_lines = []
        self.status = "Hazir. Bir komut yaz ve Enter'a bas."
        self.status_kind = "idle"        # idle | running | done | error
        self.feedback = None
        self.last_msg = ""               # son etkilesim sonucu (Alindi: ... gibi)

    @property
    def running(self):
        return self.runner is not None and not self.runner.done

    def submit(self, prompt):
        self.last_msg = ""
        if self.running:
            self.runner.stop()
        try:
            text = generate_program(prompt)
            runner = ProgramRunner(text)
        except ProgramError as e:
            self.runner, self.program_lines = None, []
            self._set("error", f"Hata: {e}")
            return
        self.runner, self.program_lines, self.feedback = runner, text.split("\n"), None
        self._set("running", "Calisiyor ...")

    def stop(self, msg="Durduruldu"):
        if self.runner:
            self.runner.stop()
        self.runner = None
        self._set("idle", msg)

    def _set(self, kind, msg):
        self.status_kind, self.status = kind, msg

    def step(self):
        """Her karede bir kez: calisan programdan bir sonraki niyeti al."""
        r = self.runner
        if r is None:
            return {}
        intent = r.step(self.feedback)
        self.feedback = None
        if r.done:
            if r.error:
                self._set("error", f"Hata: {r.error}")
            else:
                extra = ("  (" + "; ".join(r.notes[-2:]) + ")") if r.notes else ""
                self._set("done", "Bitti" + extra)
            self.runner = None
        else:
            self._set("running", f"Calisiyor: satir {r.line}/{r.nlines}")
        return intent


# --------------------------------------------------------------------------------------
# Cizim
# --------------------------------------------------------------------------------------
BOX_H = 56
MARGIN = 20
MAX_PROG_LINES = 8
ACCENT = (140, 120, 255)
MANUAL_COLOR = (50, 170, 100)
STATUS_COLORS = {"idle": (170, 170, 190), "running": (255, 230, 90),
                 "done": (120, 255, 140), "error": (255, 110, 110)}


def _fill(screen, rect, rgba, radius=10):
    s = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(s, rgba, s.get_rect(), border_radius=radius)
    screen.blit(s, rect.topleft)


def layout(ai, size, line_h):
    """(prompt kutusu, program paneli) dikdortgenleri; panelin ustu HUD'u yukari iter."""
    sw, sh = size
    box = pygame.Rect(MARGIN, sh - MARGIN - BOX_H, sw - 2 * MARGIN, BOX_H)
    rows = 1 + ((1 + min(len(ai.program_lines), MAX_PROG_LINES)) if ai.program_lines else 0)
    panel_h = rows * line_h + 16
    panel = pygame.Rect(MARGIN, box.top - 10 - panel_h, sw - 2 * MARGIN, panel_h)
    return box, panel


def draw_mode_label(screen, font_big, ai_mode):
    """Ekranin ustunde ortada: MOD: MANUEL / MOD: AI."""
    text = "MOD: AI" if ai_mode else "MOD: MANUEL"
    color = ACCENT if ai_mode else MANUAL_COLOR
    surf = font_big.render(text, True, (255, 255, 255))
    rect = pygame.Rect(0, 0, surf.get_width() + 44, surf.get_height() + 14)
    rect.midtop = (screen.get_width() // 2, 10)
    _fill(screen, rect, (*color, 225), radius=14)
    pygame.draw.rect(screen, (255, 255, 255), rect, 2, border_radius=14)
    screen.blit(surf, surf.get_rect(center=rect.center))


def draw_panel(screen, font, ai, geom):
    """Program paneli + prompt kutusu (AI modunda ekranin altinda)."""
    box, panel = geom
    lh = font.get_linesize()

    # --- program paneli ---
    _fill(screen, panel, (10, 10, 20, 205), radius=8)
    pygame.draw.rect(screen, (80, 80, 110), panel, 1, border_radius=8)
    screen.set_clip(panel)
    x, y = panel.x + 14, panel.y + 8
    if ai.program_lines:
        screen.blit(font.render("Uretilen program:", True, (150, 150, 175)), (x, y))
        y += lh
        cur = ai.runner.line if ai.running else 0
        n = len(ai.program_lines)
        start = 0
        if n > MAX_PROG_LINES:
            start = max(0, min(n - MAX_PROG_LINES, (cur or 1) - MAX_PROG_LINES // 2))
        for i in range(start, min(n, start + MAX_PROG_LINES)):
            is_cur = (i + 1) == cur
            line = f"{'>' if is_cur else ' '} {i + 1:>2}  {ai.program_lines[i]}"
            col = (255, 230, 90) if is_cur else (190, 210, 255)
            screen.blit(font.render(line, True, col), (x, y))
            y += lh
    status = ai.status + (f"   | {ai.last_msg}" if ai.last_msg else "")
    screen.blit(font.render(status, True, STATUS_COLORS[ai.status_kind]), (x, y))
    screen.set_clip(None)

    # --- prompt kutusu ---
    _fill(screen, box, (15, 15, 32, 235), radius=12)
    pygame.draw.rect(screen, ACCENT, box, 2, border_radius=12)
    text_y = box.centery - lh // 2
    label = "AI> "
    screen.blit(font.render(label, True, ACCENT), (box.x + 16, text_y))
    hint = "Enter: calistir | ESC: " + ("durdur" if ai.running else "manuel")
    hint_surf = font.render(hint, True, (130, 130, 150))
    screen.blit(hint_surf, (box.right - 16 - hint_surf.get_width(), text_y))

    inner = pygame.Rect(box.x + 16 + font.size(label)[0], box.y,
                        box.w - 32 - font.size(label)[0] - hint_surf.get_width() - 20, box.h)
    screen.set_clip(inner)
    tb = ai.box
    if not tb.text:
        ph = "orn: 2 metre ileri git, saga don 90 derece, kumandayi al   (ham program: /move_forward(1))"
        screen.blit(font.render(ph, True, (110, 110, 135)), (inner.x, text_y))
        cursor_x = 0
        offset = 0
    else:
        cursor_x = font.size(tb.text[:tb.cur])[0]
        offset = max(0, cursor_x - inner.w + 12)     # imlec hep gorunsun (yatay kaydirma)
        screen.blit(font.render(tb.text, True, (255, 255, 255)), (inner.x - offset, text_y))
    if int(time.time() * 2) % 2 == 0:               # yanip sonen imlec
        cx = inner.x + cursor_x - offset
        pygame.draw.line(screen, (255, 255, 255), (cx, text_y), (cx, text_y + lh - 4), 2)
    screen.set_clip(None)
