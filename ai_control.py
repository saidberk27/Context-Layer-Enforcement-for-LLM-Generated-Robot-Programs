"""AI modu: prompt -> (LLM) robot programi -> insan-okur talimatlar -> robotta calistirma.

Akis
    prompt + robot_baglami --llm_generate()--> program KODU --compile_program()--> AST
        AST --explain_program()-->  talimat listesi (sag ustteki kutu, canli takip)
        AST --ProgramRunner-->      kare kare niyet --> walk_house ana dongusu --> robot

Robot simulasyon hakkinda hicbir sey bilmez (robot_map.py): LLM'e verilen baglam, robotun KENDI
sensorleriyle cikardigi harita + nesne hafizasidir (describe_robot). DSL ve yorumlayici robot_dsl.py'dedir;
program calisirken sensorleri okuyup karar verebilir (while front() > 1: ...), haritada gezinebilir
(goto, explore, find...). Ekranda gosterilen talimatlar LLM'den DEGIL, koddan (AST) turetilir.

Kod uretimi (AIPanel.submit):
    '/' ile baslayan prompt  -> ham program (ornek: /move_forward(1); turn_right(90))
    .env'de CLINE_API_KEY var -> LLM (arka plan thread'i; gecersiz kodda hata mesajiyla onarim denemesi)
    yoksa / LLM hata verirse  -> kural tabanli ayristirici (basit Turkce/Ingilizce komutlar)
"""
import math
import os
import re
import sys
import textwrap
import threading
import time
from collections import namedtuple

import numpy as np
import pygame

import llm_client
import robot_map
from robot_dsl import (ProgramError, ProgramRunner, compile_program, explain_program,
                       fmt_num as _fmt)

LLM_MAX_REPAIR = 2        # gecersiz kodda LLM'e kac kez duzeltme yaptirilir

_ltlf_mods = None


def _ltlf_modules():
    """(ltlf_compiler, ltlf_spec) from knowledge/tools, or None. Arayuz bunlar olmadan da calisir."""
    global _ltlf_mods
    if _ltlf_mods is None:
        try:
            tools = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge", "tools")
            if tools not in sys.path:
                sys.path.insert(0, tools)
            import ltlf_compiler
            import ltlf_spec
            _ltlf_mods = (ltlf_compiler, ltlf_spec)
        except Exception as e:
            print("LTLf modulleri yuklenemedi:", e)
            _ltlf_mods = False
    return _ltlf_mods or None


# --------------------------------------------------------------------------------------
# Prompt -> program: LLM (Cline API)
# --------------------------------------------------------------------------------------
LLM_SYSTEM = """You control a mobile robot with a camera. The robot knows NOTHING about its world except \
what it has sensed and mapped by itself (given to you as "Robot context" with each command). Convert the \
user's command (usually Turkish) into a program in the robot DSL below.

OUTPUT ONLY THE PROGRAM CODE. No prose, no explanations, no markdown fences. Short # comments are allowed.

COORDINATES (the robot's own map frame, meters): start position = (0, 0); +y = the robot's initial heading, \
+x = initial right. heading() is in degrees: 0 = initial heading, positive = clockwise (to the right). \
Relative angles: positive = right, negative = left.

DSL = a small safe Python subset: numbers, True/False, "strings" (object names), variables, + - * / // %, \
comparisons, and/or/not, if/elif/else, while, for i in range(a[,b[,c]]), break, continue, \
def f(a, b): ... return x (top level only). No lists/tuples/dicts, attributes, imports, print, lambda. \
Do not use a function name below as a variable name.

ACTIONS (those marked ->bool return False on failure):
  move_forward(m) move_backward(m) move_left(m) move_right(m)   # meters ->bool (False = bumped); left/right strafe
  turn_left(deg) turn_right(deg)                                # rotate in place
  look_up(deg) look_down(deg) set_pitch(deg)                    # camera tilt; absolute pitch -30(up)..+60(down)
  move_until_blocked([max_m])   # walk forward until ~0.45 m before an obstacle (depth sensor) or max_m; returns meters walked
  scan()                        # spin 360 degrees in place: updates map + object memory
  explore([max_steps])          # visit unexplored areas until the whole reachable room is mapped ->bool
  goto(x, y[, tol])             # plan a path on the map and drive there ->bool
  face(x, y)                    # turn toward a map point
  find("Name")                  # search (explore) until an object of that type has been seen ->bool
  goto_object("Name")           # walk next to the object (searches first if unknown) ->bool
  aim("Name")                   # face the object and tilt the camera so the crosshair is on it ->bool
  pick_up("Name")               # find + walk + aim + pick it up ->bool        (complete macro)
  put_on("Name")                # carry the held object to that surface/furniture and put it there ->bool
                                # also puts it INTO an open container (Microwave, Fridge): open(...) it first
  open("Name")  close("Name")   # walk to the object and open / close its door or lid ->bool
  turn_on("Name")  turn_off("Name")   # walk to the appliance and switch it on / off ->bool
  interact()                    # act on what is under the crosshair (pick up / open / toggle / put down)
  drop()  wait(sec)  say("text")
  reject("reason")              # refuse the request: the program stops here, the robot does nothing.
                                # reason: short, in ENGLISH (shown on screen)

SENSORS (read the robot's own sensors / memory):
  front() back() left() right()        # free distance (m) in that direction, up to the nearest obstacle/unknown
  clearance(angle)                     # same for any relative angle (+ = right)
  most_open_direction()                # relative angle (deg) with the longest free distance on the map
  pos_x() pos_y() heading() camera_pitch()
  see("Name") ->bool (visible now)   known("Name") ->bool (remembered)   holding() -> held object name or ""
  obj_x("Name") obj_y("Name") distance_to("Name") bearing_to("Name")   # remembered object (error if unknown: check known() first)
  abs min max round int sqrt sin cos atan2(y,x) distance(x1,y1,x2,y2)  # math, angles in degrees

Object names are the detector's class names (case-insensitive, substring match: "Table" matches any table): \
Sofa ArmChair Chair CoffeeTable SideTable DiningTable Desk TVStand Television Bed Dresser Drawer Shelf \
FloorLamp HousePlant RemoteControl Laptop Book Vase Pillow Box Cup Mug Bowl KeyChain Statue Painting \
CounterTop Fridge Microwave Toaster CoffeeMachine Sink Pot Pan Plate Fork Spoon Knife ButterKnife Apple \
Bread Egg Potato Tomato Lettuce Kettle ...

Rules:
- Only left/right/front/back readings of directions the robot has already looked at are reliable; call scan() \
first (or use explore()) when you need information about directions it has not seen.
- Prefer the high-level commands (explore, find, goto_object, pick_up, put_on, goto) over hand-computed \
distances. Use sensors + while/if for reactive behaviour (e.g. walk until something is closer than 1 m).
- Use the Robot context: remembered objects are listed with map coordinates; the ASCII map shows what is known.
- Movement stops early if the robot bumps into something; check the returned bool when it matters.
- If the command is unclear, output the closest safe approximation. If the request cannot or must not be \
done, output a single line: reject("short reason in English")
- This is an ongoing conversation. Earlier commands and the programs you wrote for them appear as previous \
messages; each command message starts with the outcome of the previous program (finished / error / interrupted \
and what the robot said). Use them to resolve references such as "again", "the same", "that one", "bir daha", \
"onu", "az once", "devam et", "geri al". Only the Robot context in the LAST message is current; older \
coordinates and positions may be outdated.
- If the user asks a question (what did you see, where is X, what did you do, ...), answer it with \
say("short answer in the user's language") based on the Robot context and the conversation.

EXAMPLES (command -> program)
"odanin diger ucuna git"
scan()
turn_right(most_open_direction())
move_until_blocked()

"odanin her tarafini dolas"
explore()

"kumandayi al ve sehpanin ustune koy"
if pick_up("RemoteControl"):
    if not put_on("CoffeeTable"):
        put_on("SideTable")

"duvara kadar git, sola don, 2 metre git"
move_until_blocked()
turn_left(90)
move_forward(2)

"1 metrelik kare ciz"
for i in range(4):
    move_forward(1)
    turn_right(90)

"koltuga yaklas ve ona bak"
if goto_object("Sofa"):
    say("koltuktayim")
"""


def _extract_code(text):
    """LLM yanitindan kodu cikar (markdown blogu gelirse icini al)."""
    m = re.search(r"```[a-zA-Z0-9_+-]*[ \t]*\n(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    return textwrap.dedent(text.replace("\r\n", "\n")).strip("\n").rstrip()


MAX_HISTORY_TURNS = 8        # LLM'e verilen en fazla onceki komut sayisi
MAX_HISTORY_CHARS = 6000     # onceki komut + program + sonuc icin toplam karakter butcesi
MAX_STORED_TURNS = 50        # bellekte tutulan en fazla komut (gerisi atilir)
CLEAR_COMMANDS = ("/clear", "/temizle", "/yeni", "/reset", "/sifirla")   # sohbet gecmisini siler
RUNNING = "calisiyor"


def _outcome_note(outcome):
    return f"Onceki programin sonucu: {outcome}\n" if outcome else ""


def history_messages(history):
    """Onceki komutlar -> sohbet mesajlari. Yeniler once butceye girer, eskiler atilir.
    Her komut mesaji, bir onceki programin sonucuyla baslar. -> (mesajlar, son programin sonucu)"""
    picked, used = [], 0
    for t in reversed(history[-MAX_HISTORY_TURNS:]):
        size = len(t["prompt"]) + len(t["code"]) + len(t["outcome"])
        if picked and used + size > MAX_HISTORY_CHARS:
            break
        picked.append(t)
        used += size
    picked.reverse()
    msgs, prev = [], ""
    for t in picked:
        msgs.append({"role": "user", "content": _outcome_note(prev) + "Komut: " + t["prompt"]})
        msgs.append({"role": "assistant", "content": t["code"] or "wait(0)"})
        prev = t["outcome"]
    return msgs, prev


def llm_generate(prompt, context="", history=None):
    """Prompt (+ robot baglami + onceki komutlar) -> dogrulanmis program kodu. -> (kod, deneme sayisi)

    history: AIPanel.history (onceki komutlar). Gecersiz kod gelirse dogrulayici hatasi LLM'e geri verilir
    (en fazla LLM_MAX_REPAIR kez). llm_client.LLMError veya ProgramError firlatabilir.
    """
    past, last_outcome = history_messages(history or [])
    user = (_outcome_note(last_outcome) + (context.strip() + "\n\n" if context else "")
            + "Komut: " + prompt)
    messages = [{"role": "system", "content": LLM_SYSTEM}] + past + [{"role": "user", "content": user}]
    err = None
    for attempt in range(1, LLM_MAX_REPAIR + 2):
        code = _extract_code(llm_client.chat(messages))
        try:
            compile_program(code)
            return code, attempt
        except ProgramError as e:
            err = e
            print(f"LLM kodu gecersiz (deneme {attempt}): {e}\n{code}")
        messages += [
            {"role": "assistant", "content": code or "(empty)"},
            {"role": "user", "content": f"This program could not be validated: {err}\n"
                                        "Fix the error and write ONLY the corrected program code."},
        ]
    raise ProgramError(f"The LLM did not produce valid code ({err})")


MAX_CONTEXT_OBJECTS = 25


def describe_robot(r):
    """Robotun kendi durumu + haritasi + nesne hafizasi -> LLM icin metin (simulasyon bilgisi YOK)."""
    lines = [
        "Robot context (your own sensors and map; start = (0,0), +y = initial heading, +x = right, meters):",
        f"- pose: x={r.x:+.2f}, y={r.y:+.2f}, heading={r.th:+.0f} deg (0 = initial heading, + = right)",
        f"- camera pitch {r.pitch:+.0f} deg (+ = down, limits -30..+60); holding: {r.held or 'nothing'}",
        "- free distance by the map: front {:.1f} m, left {:.1f} m, right {:.1f} m, back {:.1f} m "
        "(up to obstacle/unknown)".format(r.clearance(0), r.clearance(-90), r.clearance(90),
                                          r.clearance(180)),
    ]
    text, scale, info = r.ascii_map()
    if info["empty"]:
        lines.append("- map: EMPTY (nothing observed yet) -> use scan() / explore() first")
    else:
        lines.append(f"- map ('#' obstacle, '.' free, ' ' unknown, ^>v< you, letters = objects); "
                     f"each character = {scale:.1f} m; x from {info['x0']:+.1f} to {info['x1']:+.1f} m "
                     f"(left to right), y from {info['y0']:+.1f} to {info['y1']:+.1f} m (bottom to top); "
                     f"x = {info['x0']:+.1f} + (col+0.5)*{scale:.1f}, y = {info['y1']:+.1f} - (row+0.5)*{scale:.1f}:")
        lines.append(text)
    if info["legend"]:
        lines.append("- letters: " + ", ".join(f"{k}={v}" for k, v in info["legend"].items()))
    seen_now = {v["label"] for v in r.visible}
    objs = []
    for label, lms in sorted(r.landmarks.items()):
        for lm in lms:
            d, b = r.rel(lm["x"], lm["y"])
            objs.append((d, f"  {label}: x={lm['x']:+.2f}, y={lm['y']:+.2f}, height {lm['h']:.2f} m "
                            f"({d:.1f} m away, bearing {b:+.0f} deg)"
                            + (" [visible now]" if label in seen_now else "")))
    objs.sort(key=lambda o: o[0])
    if objs:
        lines.append("- remembered objects (nearest first):")
        lines += [o[1] for o in objs[:MAX_CONTEXT_OBJECTS]]
    else:
        lines.append("- remembered objects: none yet")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Prompt -> program: ham / kural tabanli (LLM yoksa ya da hata verirse)
# --------------------------------------------------------------------------------------
_TR = str.maketrans("ığüşöç", "igusoc")   # ı ğ ü ş ö ç
_REPEAT = re.compile(r"(\d+)\s*(?:kere|kez|defa|times)\b")
_SPLIT = re.compile(r"\s*(?:[,;]|(?<!\d)\.(?!\d)|\b(?:ve|sonra|ardindan|then|and)\b)\s*")
_NUM = re.compile(r"(\d+(?:[.,]\d+)?)")


def _fold(s):
    """Kucuk harfe cevir ve Turkce karakterleri ASCII'ye indir (I/İ tuzagina dikkat)."""
    return s.replace("İ", "i").replace("I", "ı").lower().translate(_TR)


# Turkce nesne adi (on ek) -> algilayici sinif adi (kural tabanli yedek icin)
_OBJ_TR = {"kumanda": "RemoteControl", "kanepe": "Sofa", "koltuk": "Sofa", "sehpa": "CoffeeTable",
           "masa": "Table", "sandalye": "Chair", "yatak": "Bed", "televizyon": "Television",
           "tv": "Television", "bilgisayar": "Laptop", "kitap": "Book", "vazo": "Vase",
           "yastik": "Pillow", "bitki": "HousePlant", "lamba": "FloorLamp", "kutu": "Box",
           "bardak": "Cup", "kupa": "Mug", "tabak": "Bowl"}


def _parse_clause(c):
    """Tek bir komut cumlesi -> program satiri (birden cok satir olabilir); anlasilamazsa None."""
    toks = re.findall(r"[a-z]+", c)

    def has(*prefixes):
        return any(t.startswith(p) for t in toks for p in prefixes)

    def is_(*words):
        return any(t in words for t in toks)

    m = _NUM.search(c)
    n = float(m.group(1).replace(",", ".")) if m else None
    obj = next((lab for t in toks for key, lab in _OBJ_TR.items() if t.startswith(key)), None)

    if is_("bekle", "wait"):
        return f"wait({_fmt(n if n is not None else 1)})"
    if obj:
        if is_("bul", "ara", "find"):
            return f'find("{obj}")'
        if is_("koy", "birak", "yerlestir", "put"):
            return f'put_on("{obj}")'
        if is_("al", "kap", "kaldir", "tut", "getir", "pick", "grab", "pickup"):
            return f'pick_up("{obj}")'
        if has("git", "gid", "yaklas", "gel") or is_("goto", "go"):
            return f'goto_object("{obj}")'
        if has("bak") or is_("aim"):
            return f'aim("{obj}")'
    if is_("birak", "drop"):
        return "drop()"
    if has("kesfet", "dolas", "gez", "harital") or is_("explore"):
        return "explore()"
    if is_("tara", "tarama", "scan"):
        return "scan()"
    if has("diger") and has("uc"):               # odanin diger ucuna git
        return "scan()\nturn_right(most_open_direction())\nmove_until_blocked()"
    if (has("duvar", "engel") and (has("git", "gid", "ilerle", "yuru") or is_("kadar"))):
        return "move_until_blocked()"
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
    """Prompt -> program metni, LLM'siz (ProgramError: uretilemedi).

    '/' ile baslayan prompt ham program sayilir (ornek:  /move_forward(1); turn_right(90) ).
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
            lines.extend(cmd.split("\n"))
        else:
            bad.append(c)
    if bad:
        raise ProgramError("Could not understand: " + "; ".join(f"'{b}'" for b in bad)
                           + "  (start with '/' for a raw program)")
    if not lines:
        raise ProgramError("No command found")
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
    """AI modunun durumu: prompt kutusu, kod uretimi (LLM thread'i), calisan program, talimatlar."""

    def __init__(self, robot):
        self.robot = robot               # robot_map.Robot: sensorler, harita, nesne hafizasi
        self.box = PromptBox()
        self.runner = None               # calisan program
        self.view = None                 # talimat kutusunun izledigi son program (bitince de kalir)
        self.program_lines = []
        self.instructions = []           # explain_program() ciktisi
        self.source = ""                 # kodun kaynagi: LLM | kural | ham
        self.gen_info = ""               # uretim notu (sure, deneme sayisi, LLM hatasi...)
        self.status = "Ready. Type a command and press Enter."
        self.status_kind = "idle"        # idle | thinking | running | done | error
        self.feedback = None
        self.last_msg = ""               # son etkilesim sonucu (Alindi: ... gibi)
        self._prompt = ""
        self._job = 0                    # son LLM isteginin numarasi
        self._pending = None             # beklenen istek numarasi (None = beklenen yok)
        self._result = None              # (numara, ("ok", (kod, deneme)) | ("err", hata)) - thread yazar
        self._t0 = 0.0
        self.history = []                # sohbet gecmisi: {"prompt", "code", "source", "outcome"} (eskiden yeniye)
        self._turn = None                # calismakta olan komutun gecmis kaydi
        self.ltlf = None                 # programin LTLf'i: ltlf_compiler.compile_tree() sonucu (ya da None)
        self.ltlf_error = ""
        self.spec = None                 # komuttan (programdan bagimsiz) LTLf: [{"clause", "check"}] ya da None
        self.spec_state = ""             # "" | "waiting" | "done" | "error: ..."
        self._spec_job = 0
        self._spec_result = None         # (numara, ("ok", liste) | ("err", metin)) - thread yazar
        # demo kancalari (demo_robot.py doldurur; None = normal davranis)
        self.context_extra = None        # () -> str: robot baglaminin ONUNE eklenen bilgi (ev bilgisi, kurallar)
        self.gate = None                 # (ast) -> None | {"code", "reason"}: calistirmadan once kontrol
        self.on_submit = None            # (prompt) -> None: kullanicinin yazdigi her komut (yansitma icin)
        self.verdict = None              # son on-kontrol karari (gate) ya da None
        self.llm = None                  # (prompt, context, history) -> (kod, deneme[, not]); None = llm_generate
        self.spec_llm = True             # False: komuttan bagimsiz LTLf icin ikinci LLM cagrisi yapilmaz
        self.rule_fallback = True        # False: LLM yoksa / hata verirse kural tabanliya DUSME, hatayi goster

    def _compile_ltlf(self, tree, prompt, source):
        """Uretilen programi LTLf'e cevir (deterministik, anlik); komut dogal dilse, bagimsiz spec'i arka planda iste."""
        mods = _ltlf_modules()
        if not mods:
            self.ltlf_error = "LTLf modulu yuklenemedi"
            return
        compiler, spec_mod = mods
        try:
            atoms_doc = compiler.load_atoms()
            self.ltlf = compiler.compile_tree(tree, atoms_doc)
        except Exception as e:      # arayuzu asla bozma
            self.ltlf_error = f"{type(e).__name__}: {e}"[:120]
            return
        if source == "ham" or not llm_client.available() or not self.spec_llm:
            return
        compiled = list(self.ltlf["clauses"])
        self._spec_job += 1
        job = self._spec_job
        self.spec_state = "waiting"

        def work():
            try:
                spec = spec_mod.independent_spec(prompt, atoms_doc)
                checks = spec_mod.cross_check(compiled, spec["clauses"])
                res = ("ok", [{"clause": c, "check": k} for c, k in zip(spec["clauses"], checks)])
            except Exception as e:
                res = ("err", (str(e) or type(e).__name__)[:120])
            self._spec_result = (job, res)

        threading.Thread(target=work, name="ltlf-spec", daemon=True).start()

    def _poll_spec(self):
        r = self._spec_result
        if r is None or r[0] != self._spec_job:
            return
        self._spec_result = None
        kind, val = r[1]
        if kind == "ok":
            self.spec, self.spec_state = val, "done"
        else:
            self.spec_state = "error: " + val

    def clear_history(self):
        """Sohbet gecmisini sil (LLM onceki komutlari unutur). Calisan program etkilenmez."""
        n = len(self.history)
        self.history = []
        self._turn = None
        self.last_msg = f"Chat history cleared ({n} commands)" if n else "Chat history already empty"

    def _finish_turn(self, outcome):
        """Calisan komutun sonucunu gecmise yaz."""
        if self._turn is not None:
            self._turn["outcome"] = outcome[:200]
            self._turn = None

    @property
    def running(self):
        return self.runner is not None and not self.runner.done

    @property
    def generating(self):
        return self._pending is not None

    @property
    def busy(self):
        return self.running or self.generating

    def submit(self, prompt, context=None, mirrored=False):
        """Promptu koda cevir ve calistir. LLM varsa uretim arka planda yapilir (oyun donmaz).
        context verilmezse robotun o anki haritasi/hafizasindan uretilir (ana thread'de).
        mirrored: komut baska bir robot penceresinden yansitildi (on_submit tekrar cagrilmaz)."""
        self.last_msg = ""
        if self.on_submit and not mirrored:
            self.on_submit(prompt)
        if prompt.strip().lower() in CLEAR_COMMANDS:
            self.clear_history()
            return
        if context is None:
            context = describe_robot(self.robot)
            if self.context_extra:
                context = self.context_extra() + "\n\n" + context
        self._halt()
        self._clear()
        hist = [dict(t) for t in self.history]       # thread'e anlik goruntu (ana thread degistirebilir)
        p = self._prompt = prompt.strip()
        if not p.startswith("/") and not llm_client.available() and not self.rule_fallback:
            self._set("error", "LLM off: no CLINE_API_KEY in .env (rule-based fallback disabled)")
            print("LLM kapali: .env'de CLINE_API_KEY yok")
            return
        if p.startswith("/") or not llm_client.available():
            src = "ham" if p.startswith("/") else "kural"
            try:
                self._start(generate_program(p), src,
                            "" if src == "ham" else "LLM off (no CLINE_API_KEY in .env)")
            except ProgramError as e:
                self._set("error", f"Error: {e}")
            return

        self._job += 1
        job = self._pending = self._job
        self._t0 = time.time()
        self._set("thinking", "Generating code (LLM) ...")

        gen = self.llm or llm_generate

        def work():
            try:
                res = ("ok", gen(p, context, hist))
            except Exception as e:      # LLMError, ProgramError, beklenmeyen hatalar
                res = ("err", e)
            self._result = (job, res)

        threading.Thread(target=work, name="llm-codegen", daemon=True).start()

    def _poll(self):
        """LLM thread'inin sonucunu al (ana thread'de, her karede)."""
        if self._pending is None:
            return
        r = self._result
        if r is None or r[0] != self._pending:
            self.status = f"Generating code ({llm_client.model_name()}) ... {time.time() - self._t0:.1f} s"
            return
        self._pending = self._result = None
        kind, val = r[1]
        dt = time.time() - self._t0
        if kind == "ok":
            code, attempts, *rest = val
            note = rest[0] if rest else ""          # ornek: "recorded" (demo kaydindan tekrar oynatildi)
            try:
                self._start(code, f"LLM {note}".strip(), f"{llm_client.model_name()} | {dt:.1f} s"
                            + (f" | {attempts} attempts" if attempts > 1 else "")
                            + (f" | {note}" if note else ""))
            except ProgramError as e:
                self._set("error", f"Error: {e}")
            return
        msg = str(val)[:160] or type(val).__name__
        print("LLM hatasi:", msg)
        if not self.rule_fallback:          # demo: sessizce kural tabanliya dusme (robot alakasiz bir sey yapar)
            self._set("error", f"LLM error: {msg}")
            return
        try:   # LLM olmadi -> kural tabanli dene
            self._start(generate_program(self._prompt), "kural", f"LLM error: {msg}")
        except ProgramError:
            self._set("error", f"LLM error: {msg}")

    def _start(self, text, source, info=""):
        runner = ProgramRunner(text, self.robot)        # ProgramError firlatabilir
        self.runner = self.view = runner
        self.program_lines = text.split("\n")
        self.instructions = explain_program(runner.tree)
        self.source, self.gen_info, self.feedback = source, info, None
        self._turn = {"prompt": self._prompt, "code": text, "source": source, "outcome": RUNNING}
        self.history.append(self._turn)
        del self.history[:-MAX_STORED_TURNS]
        self._set("running", "Running ...")
        print(f"Program ({source}):\n{text}")
        self._compile_ltlf(runner.tree, self._prompt, source)
        if self.gate:                       # on kontrol: program robota hic ulasmadan reddedilebilir
            try:
                v = self.gate(runner.tree)
            except Exception as e:          # kontrol hatasi arayuzu bozmasin; guvenli taraf: reddet
                v = {"code": "GATE", "reason": f"pre-check failed to run ({type(e).__name__}: {e})"[:160]}
            self.verdict = v
            if v:
                runner.stop()
                self.runner = None
                msg = f"REJECTED (pre-check, {v['code']}): {v['reason']}"
                self._set("rejected", msg)
                self._finish_turn(msg)
                print(msg)

    def _halt(self):
        if self.runner:
            self.runner.stop()
            self._finish_turn("yarida kesildi (durduruldu ya da yeni komut verildi)")
        self.runner = None
        self._pending = None                # beklenen LLM sonucu gelirse yok sayilir

    def _clear(self):
        self.view, self.program_lines, self.instructions = None, [], []
        self.source = self.gen_info = ""
        self.ltlf, self.ltlf_error, self.spec, self.spec_state = None, "", None, ""
        self.verdict = None
        self._spec_job += 1                 # onceki programin spec sonucu gelirse yok sayilir

    def stop(self, msg="Stopped"):
        self._halt()
        self._set("idle", msg)

    def _set(self, kind, msg):
        self.status_kind, self.status = kind, msg

    def step(self):
        """Her karede bir kez: LLM sonucunu kontrol et, calisan programdan bir sonraki niyeti al."""
        self._poll()
        self._poll_spec()
        r = self.runner
        if r is None:
            return {}
        intent = r.step(self.feedback)
        self.feedback = None
        if r.done:
            if r.error:
                self._set("error", f"Error: {r.error}")
                self._finish_turn(f"HATA: {r.error}")
            elif r.rejected:
                self._set("rejected", f"REJECTED: {r.rejected}")
                self._finish_turn(f"robot istegi reddetti: {r.rejected}")
            elif r.problems:                # program bitti ama robot bir adimi yapamadi: "Done" demek yaniltici
                self._set("error", "Not completed: " + "; ".join(r.problems[-2:]))
                self._finish_turn("tamamlanamadi; robot notlari: " + "; ".join(r.notes[-3:]))
                print(f"Program finished with problems: {'; '.join(r.problems)}")
            else:
                self._set("done", "Done")
                self._finish_turn("bitti")
            self.runner = None
        else:
            self._set("running", f"Running: line {r.line}/{r.nlines}")
        return intent


# --------------------------------------------------------------------------------------
# Cizim
# --------------------------------------------------------------------------------------
BOX_H = 56
MARGIN = 20
MAX_PROG_LINES = 8
RIGHT_FRAC, RIGHT_MIN = 0.30, 380   # sag sutun genisligi (ekran orani, en az piksel)
INDENT = 22                          # talimat kutusunda her ic ice seviye icin girinti
ICON_W = 24
ACCENT = (140, 120, 255)
ACCENT_LIGHT = (190, 180, 255)
MANUAL_COLOR = (50, 170, 100)
STATUS_COLORS = {"idle": (170, 170, 190), "thinking": (120, 200, 255), "running": (255, 230, 90),
                 "done": (120, 255, 140), "error": (255, 110, 110), "rejected": (255, 160, 60)}
STEP_COLORS = {"done": (120, 220, 140), "active": (255, 230, 90), "warn": (255, 110, 110),
               "pending": (200, 205, 225)}

# box: prompt kutusu (sol alt) | panel: kod paneli (kutunun ustu) |
# instr: talimat kutusu (sag ust) | reserved: sag alt (ileride baska bir sey icin bos)
# ltlf: LTLf kutusu (durum satirinin ustu; icerik yoksa yuksekligi 0)
Layout = namedtuple("Layout", "box panel instr reserved ltlf")
LTLF_MAX_ROWS = 9


def ltlf_lines(ai):
    """LTLf kutusunun satirlari: [(metin, renk)]. Once programin LTLf'i, sonra komuttan cikarilan LTLf ve karsilastirma."""
    out = []
    r = ai.ltlf
    if r is None:
        if ai.ltlf_error:
            out.append((f"LTLf could not be produced: {ai.ltlf_error}", STEP_COLORS["warn"]))
        return out
    for c in r["clauses"]:
        bad = c["id"] in r["unenforceable"]
        out.append((f"[{c['role']}] {c['ltlf']['formula']}" + ("   (not checkable yet)" if bad else ""),
                    (150, 150, 175) if bad else ACCENT_LIGHT))
    if not r["clauses"]:
        out.append(("the program has no effect expressible in atoms", (150, 150, 175)))
    if ai.spec_state == "waiting":
        out.append(("deriving LTLf from the command (LLM) ...", STATUS_COLORS["thinking"]))
    elif ai.spec_state.startswith("error"):
        out.append((f"no LTLf from the command ({ai.spec_state[7:]})", STEP_COLORS["warn"]))
    for s in ai.spec or []:
        st = s["check"]["status"]
        tag, col = {"covered": ("OK  ", STEP_COLORS["done"]), "not_covered": ("DIFF", STEP_COLORS["warn"]),
                    "unchecked": ("?   ", (150, 150, 175))}[st]
        out.append((f"{tag} command: {s['clause']['ltlf']['formula']}", col))
        if st == "not_covered":
            steps = " > ".join("{" + ",".join(x) + "}" for x in s["check"]["counterexample"])
            out.append((f"     the program also allows: {steps}", (200, 150, 150)))
    return out


def _fill(screen, rect, rgba, radius=10):
    s = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(s, rgba, s.get_rect(), border_radius=radius)
    screen.blit(s, rect.topleft)


def _wrap(font, text, width):
    """Kelime kaydirma: metni width pikseline sigan satirlara bol."""
    lines, cur = [], ""
    for w in text.split(" "):
        t = f"{cur} {w}" if cur else w
        if not cur or font.size(t)[0] <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def layout(ai, size, line_h):
    """Ekran yerlesimi. Sol sutun: kod paneli + prompt kutusu; sag sutun: talimatlar + rezerve alan."""
    sw, sh = size
    rw = max(RIGHT_MIN, int(sw * RIGHT_FRAC))
    rx = sw - MARGIN - rw
    mid = sh // 2
    instr = pygame.Rect(rx, MARGIN, rw, mid - MARGIN - MARGIN // 2)
    reserved = pygame.Rect(rx, mid + MARGIN // 2, rw, sh - MARGIN - (mid + MARGIN // 2))

    lw = rx - 2 * MARGIN
    box = pygame.Rect(MARGIN, sh - MARGIN - BOX_H, lw, BOX_H)
    panel_h = line_h + 16          # sadece durum satiri (uretilen kod ekranda gosterilmez)
    panel = pygame.Rect(MARGIN, box.top - 10 - panel_h, lw, panel_h)
    n = len(ltlf_lines(ai))
    rows = min(n, LTLF_MAX_ROWS) + (1 if n > LTLF_MAX_ROWS else 0)
    h = (rows + 1) * line_h + 16 if n else 0          # + baslik satiri
    ltlf = pygame.Rect(MARGIN, panel.top - 10 - h, lw, h) if h else pygame.Rect(MARGIN, panel.top, lw, 0)
    return Layout(box, panel, instr, reserved, ltlf)


def draw_ltlf(screen, font, ai, rect):
    """Sol alt: programin LTLf'i ve (varsa) komuttan cikarilan LTLf ile karsilastirma."""
    if rect.h <= 0:
        return
    lines = ltlf_lines(ai)
    lh = font.get_linesize()
    _fill(screen, rect, (10, 10, 22, 215), radius=10)
    pygame.draw.rect(screen, ACCENT, rect, 2, border_radius=10)
    screen.set_clip(rect.inflate(-4, -4))
    x, y = rect.x + 14, rect.y + 8
    screen.blit(font.render("LTLf", True, ACCENT_LIGHT), (x, y))
    y += lh + 2
    shown = lines[:LTLF_MAX_ROWS]
    if len(lines) > LTLF_MAX_ROWS:
        shown = shown + [(f"... +{len(lines) - LTLF_MAX_ROWS} lines (console / .meta.json)", (130, 130, 155))]
    width = rect.w - 28
    for text, col in shown:
        while font.size(text)[0] > width and len(text) > 8:
            text = text[:-4] + "..."
        screen.blit(font.render(text, True, col), (x, y))
        y += lh
    screen.set_clip(None)


def draw_mode_label(screen, font_big, ai_mode):
    """Ekranin ustunde ortada: MOD: MANUEL / MOD: AI."""
    text = "MODE: AI" if ai_mode else "MODE: MANUAL"
    color = ACCENT if ai_mode else MANUAL_COLOR
    surf = font_big.render(text, True, (255, 255, 255))
    rect = pygame.Rect(0, 0, surf.get_width() + 44, surf.get_height() + 14)
    rect.midtop = (screen.get_width() // 2, 10)
    _fill(screen, rect, (*color, 225), radius=14)
    pygame.draw.rect(screen, (255, 255, 255), rect, 2, border_radius=14)
    screen.blit(surf, surf.get_rect(center=rect.center))


def _step_state(it, r, active_line):
    if r is None:
        return "pending"
    if active_line and (it["line"] == active_line or active_line in it["body"]):
        return "active"
    if it["line"] in r.warn_lines:
        return "warn"
    if r.finished or it["line"] in r.done_lines:
        return "done"
    return "pending"


def _step_icon(screen, state, is_loop, cx, cy):
    col = STEP_COLORS[state]
    if state == "active" and not is_loop:
        pygame.draw.polygon(screen, col, [(cx - 5, cy - 7), (cx - 5, cy + 7), (cx + 7, cy)])
    elif state in ("done", "warn"):
        pygame.draw.circle(screen, col, (cx, cy), 6)
    else:   # bekleyen adim ya da calisan dongu: halka
        pygame.draw.circle(screen, col, (cx, cy), 6, 2)


def draw_instructions(screen, font, ai, rect, compact=False):
    """Sag ust: koddan turetilen talimatlar; calisan adim, biten adimlar, dongu turu, ilerleme.
    compact: cercevesiz, tek satir baslik (gecmis / uretim notu gosterilmez) - iki robotlu demo icin."""
    lh = font.get_linesize()
    pad = 14
    if compact:
        _fill(screen, rect, (12, 12, 20, 190), radius=10)
    else:
        _fill(screen, rect, (10, 10, 22, 215), radius=12)
        pygame.draw.rect(screen, ACCENT, rect, 2, border_radius=12)
    screen.set_clip(rect.inflate(-4, -4))
    x0, y = rect.x + pad, rect.y + (6 if compact else 10)
    inner_w = rect.w - 2 * pad

    title = font.render("Plan" if compact else "INSTRUCTIONS", True,
                        (140, 140, 158) if compact else ACCENT_LIGHT)
    screen.blit(title, (x0, y))
    if ai.history and not compact:
        mem = font.render(f"history: {len(ai.history)} commands (/clear)", True, (110, 110, 135))
        screen.blit(mem, (x0 + title.get_width() + 12, y))
    if compact:
        note = "recorded" if "recorded" in (ai.gen_info or "") else ""
        if note:
            tag = font.render(note, True, (110, 110, 130))
            screen.blit(tag, (rect.right - pad - tag.get_width(), y))
    elif ai.source:
        src = {"kural": "rule-based", "ham": "raw code"}.get(ai.source, ai.source)
        tag = font.render(f"[{src}]", True, (150, 150, 175))
        screen.blit(tag, (rect.right - pad - tag.get_width(), y))
    y += lh
    if ai.gen_info and not compact:
        for part in _wrap(font, ai.gen_info, inner_w)[:2]:
            screen.blit(font.render(part, True, (130, 130, 155)), (x0, y))
            y += lh
    if compact:
        y += 4
    else:
        pygame.draw.line(screen, (70, 70, 100), (x0, y + 3), (rect.right - pad, y + 3), 1)
        y += 10

    if compact and ai.verdict:               # on kontrol reddetti: adimlar listelenmez (hic calismadi)
        screen.blit(font.render("not run - rejected by the pre-check", True, (255, 170, 70)), (x0, y))
        screen.set_clip(None)
        return

    items = ai.instructions
    if not items:
        if ai.generating:
            dots = "." * (1 + int(time.time() * 3) % 3)
            msg = f"Generating code{dots}"
        elif ai.status_kind == "error":
            msg = ai.status
        else:
            msg = "No program yet. Type a command in the box below."
        col = STATUS_COLORS[ai.status_kind] if ai.status_kind != "idle" else (150, 150, 175)
        for part in _wrap(font, msg, inner_w):
            screen.blit(font.render(part, True, col), (x0, y))
            y += lh
        screen.set_clip(None)
        return

    r = ai.view
    active_line = r.line if (r is not None and ai.running) else 0

    # her talimat bir ya da daha fazla satira kayabilir
    rows = []    # (talimat, metin, ilk satir mi)
    for it in items:
        label = it["text"]
        if it["kind"] == "loop" and r is not None and it["line"] in r.loop_iter:
            i, n = r.loop_iter[it["line"]]
            label += f" (round {i}/{n})" if n is not None else f" (round {i})"
        width = inner_w - it["depth"] * INDENT - ICON_W
        for j, part in enumerate(_wrap(font, label, width)):
            rows.append((it, part, j == 0))

    max_rows = max(1, (rect.bottom - 8 - y) // lh)
    start = 0
    if len(rows) > max_rows:   # calisan adim gorunur kalsin
        act = next((k for k, (it, _, first) in enumerate(rows)
                    if first and it["line"] == active_line), 0)
        start = max(0, min(len(rows) - max_rows, act - max_rows // 3))

    for it, part, first in rows[start:start + max_rows]:
        state = _step_state(it, r, active_line)
        x = x0 + it["depth"] * INDENT
        if first:
            _step_icon(screen, state, it["kind"] != "cmd", x + 8, y + lh // 2)
        screen.blit(font.render(part, True, STEP_COLORS[state]), (x + ICON_W, y))
        if (first and state == "active" and it["kind"] == "cmd" and r is not None
                and r.progress is not None):
            bar_w = inner_w - it["depth"] * INDENT - ICON_W
            pygame.draw.rect(screen, (60, 60, 80), (x + ICON_W, y + lh - 3, bar_w, 3))
            pygame.draw.rect(screen, STEP_COLORS["active"],
                             (x + ICON_W, y + lh - 3, int(bar_w * r.progress), 3))
        y += lh
    if start + max_rows < len(rows):
        more = font.render(f"... +{len(rows) - start - max_rows} lines", True, (130, 130, 155))
        screen.blit(more, (rect.right - pad - more.get_width(), rect.bottom - 6 - lh))
    screen.set_clip(None)


_small_font = None


def draw_minimap(screen, font, robot, rect, compact=False, labels=None):
    """Sag alt: robotun kendi cizdigi harita (bilinmeyen koyu, bos mavi-gri, engel beyaz),
    gecilen yol, hafizadaki nesneler (sari nokta + ad) ve robot (ucgen = bakis yonu).
    compact: cercevesiz; baslikta poz yerine bilinen nesne sayisi (iki robotlu demo icin).
    labels: verilirse yalnizca bu tiplerin adi yazilir (digerleri kucuk nokta)."""
    global _small_font
    if _small_font is None:
        _small_font = pygame.font.SysFont("dejavusansmono,monospace", 14)
    lh = font.get_linesize()
    if compact:
        _fill(screen, rect, (12, 12, 20, 190), radius=10)
    else:
        _fill(screen, rect, (10, 10, 22, 215), radius=12)
        pygame.draw.rect(screen, ACCENT, rect, 2, border_radius=12)
    screen.set_clip(rect.inflate(-4, -4))
    if compact:
        screen.blit(font.render("Map", True, (140, 140, 158)), (rect.x + 14, rect.y + 6))
        n = len(robot.landmarks)
        info = f"{n} object types known" if n else "empty"
    else:
        screen.blit(font.render("MAP", True, ACCENT_LIGHT), (rect.x + 14, rect.y + 8))
        info = f"x {robot.x:+.1f}  y {robot.y:+.1f}  hdg {robot.th:+.0f}"
    tag = font.render(info, True, (110, 110, 130) if compact else (150, 150, 175))
    screen.blit(tag, (rect.right - 14 - tag.get_width(), rect.y + (6 if compact else 8)))

    area = pygame.Rect(rect.x + 10, rect.y + 12 + lh, rect.w - 20, rect.h - 22 - lh)
    if area.w > 20 and area.h > 20:
        rgb, (i0, i1, j0, j1) = robot.render_rgb()
        nx, ny = rgb.shape[:2]
        sc = min(area.w / nx, area.h / ny)
        size = (max(1, int(nx * sc)), max(1, int(ny * sc)))
        surf = pygame.transform.scale(pygame.surfarray.make_surface(np.ascontiguousarray(rgb)), size)
        ox, oy = area.x + (area.w - size[0]) // 2, area.y + (area.h - size[1]) // 2
        screen.blit(surf, (ox, oy))

        def px(x, y):
            ci, cj = robot_map.cell(x, y)
            return ox + (ci - i0 + 0.5) * sc, oy + (j1 - cj + 0.5) * sc

        if len(robot.trail) >= 2:
            pygame.draw.lines(screen, (120, 200, 255), False,
                              [px(x, y) for x, y in robot.trail[-400:]], 1)
        for label, lms in robot.landmarks.items():
            named = labels is None or label in labels
            for lm in lms:
                p = px(lm["x"], lm["y"])
                if named:
                    pygame.draw.circle(screen, (255, 200, 80), p, 4)
                    screen.blit(_small_font.render(label[:12], True, (255, 225, 140)), (p[0] + 6, p[1] - 8))
                else:
                    pygame.draw.circle(screen, (150, 135, 90), p, 2)
        cx, cy = px(robot.x, robot.y)
        a = math.radians(robot.th)
        fx, fy = math.sin(a), -math.cos(a)          # ekranda ileri (y yukari = ekranda asagi/yukari ters)
        rx, ry = math.cos(a), math.sin(a)           # ekranda sag
        pygame.draw.polygon(screen, (90, 255, 140), [
            (cx + fx * 10, cy + fy * 10),
            (cx - fx * 6 + rx * 6, cy - fy * 6 + ry * 6),
            (cx - fx * 6 - rx * 6, cy - fy * 6 - ry * 6)])
    screen.set_clip(None)


def draw_reserved(screen, font, ai, rect):
    """Sag alt alan: robotun haritasi."""
    draw_minimap(screen, font, ai.robot, rect)


def draw_panel(screen, font, ai, geom):
    """AI modu arayuzu: kod paneli + prompt kutusu (sol alt), talimatlar (sag ust), rezerve (sag alt)."""
    box, panel = geom.box, geom.panel
    lh = font.get_linesize()

    # --- durum satiri (uretilen Python kodu gosterilmez; talimatlar sag ustte) ---
    _fill(screen, panel, (10, 10, 20, 205), radius=8)
    pygame.draw.rect(screen, (80, 80, 110), panel, 1, border_radius=8)
    screen.set_clip(panel)
    x, y = panel.x + 14, panel.y + 8
    status = ai.status + (f"   | {ai.last_msg}" if ai.last_msg else "")
    screen.blit(font.render(status, True, STATUS_COLORS[ai.status_kind]), (x, y))
    screen.set_clip(None)

    # --- prompt kutusu ---
    _fill(screen, box, (15, 15, 32, 235), radius=12)
    pygame.draw.rect(screen, ACCENT, box, 2, border_radius=12)
    text_y = box.centery - lh // 2
    label = "AI> "
    screen.blit(font.render(label, True, ACCENT), (box.x + 16, text_y))
    hint = "Enter: run | ESC: " + ("stop" if ai.busy else "manual")
    hint_surf = font.render(hint, True, (130, 130, 150))
    screen.blit(hint_surf, (box.right - 16 - hint_surf.get_width(), text_y))

    inner = pygame.Rect(box.x + 16 + font.size(label)[0], box.y,
                        box.w - 32 - font.size(label)[0] - hint_surf.get_width() - 20, box.h)
    screen.set_clip(inner)
    tb = ai.box
    if not tb.text:
        ph = "e.g. take the remote and put it on the coffee table   (raw code: /move_forward(1))"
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

    # --- sag sutun ---
    draw_instructions(screen, font, ai, geom.instr)
    draw_reserved(screen, font, ai, geom.reserved)
    draw_ltlf(screen, font, ai, geom.ltlf)
