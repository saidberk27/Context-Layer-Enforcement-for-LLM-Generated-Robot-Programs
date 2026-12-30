"""En basit ProcTHOR evi (tek oda) icinde WASD ile yuru - tam ekran.

Modlar (ekranin ustunde "MOD: MANUEL" / "MOD: AI" yazar)
    TAB          MANUEL <-> AI mod gecisi
    F2           3. sahis / 1. sahis kamera (her iki modda)
    AI modunda klavye prompt kutusuna yazar (WASD vb. devre disi):
        Enter = promptu programa cevir ve calistir | ESC = programi durdur (bossa manuel moda don)
        Up/Down = komut gecmisi | ornek: "2 metre ileri git, saga don 90 derece, kumandayi al"
        '/' ile baslayan prompt ham programdir: /move_forward(1); turn_right(90)
    Prompt -> program kodunu LLM (Cline API, .env'deki CLINE_API_KEY) uretir. LLM'e simulasyon bilgisi
    DEGIL, robotun kendi cizdigi harita + nesne hafizasi gonderilir (robot_map.py; derinlik kamerasi +
    nesne algilayici, sim_sensors.py). Program calisirken sensorleri okuyup karar verebilir, haritada
    gezinebilir (robot_dsl.py). Sag ustteki kutu talimatlari, sag alttaki kutu robotun haritasini
    canli gosterir. Anahtar yoksa kural tabanli ayristirici kullanilir.

Kontroller (MANUEL mod)
    W / S        ileri / geri
    A / D        sola / saga kay (strafe)
    Fare         etrafa bak (yaw + pitch). Imlec gizli; ekranin sag/sol kenarina dayarsan
                 donmeye devam eder (sinirsiz 360). Imlec ekrandan cikarsa M ile fareyi kapat.
    Q / E        sola / saga don (fare calismazsa)
    Ok tuslari   sol/sag = don, yukari/asagi = yukari/asagi bak
    SHIFT        kosma
    F / Sol tik  nisangahtaki nesneyle etkilesim:
                   - elin bossa: nesneyi AL (kumanda, kupa...), yoksa kapak/kapi AC-KAPAT, TV vb. AC-KAPAT
                     (alma yardimcisi: nisangah tam nesnede olmasa da, ona cok yakin alinabilir bir nesne
                      varsa direkt alinir; HUD'da "~yardim" yazar. Ayarlar: ASSIST_* sabitleri)
                   - elin doluysa: bakilan yuzeye (masa, dolap...) KOY
    G            eldeki nesneyi birak
    V            3. sahis (robotu goren) / 1. sahis kamera arasinda gecis
                 (nisangah yalnizca 1. sahista cizilir; 3. sahista baktigin nesnenin adi
                  sol alttaki yazida gorunur. Nisan almak icin V ile 1. sahisa gec.)
    Fare tekerlegi  3. sahis kamera mesafesi (yakinlastir/uzaklastir)
    M            fare ile bakisi ac/kapat
    R            yeni rastgele ev
    ESC          cikis

Calistirma (WSL2 icinde):
    source ~/procthor-env/bin/activate
    python walk_house.py [--seed 7] [--room LivingRoom] [--res 854x480] [--quality Low] [--windowed]
                         [--kit] [--strip Toaster,Pot]
    --kit: eksik mutfak nesnelerini tezgaha ekler (scene_setup.py); --strip: tipleri sahneden siler.
    Ornek (K1 sahnesi): python walk_house.py --room Kitchen --kit

Iki robotlu demo (demo_robot.py, demo/DEMO.md):
    --profile home|fresh   Robot 1 (ev bilgisi + kurallar + on kontrol) / Robot 2 (baglam yok); AI modunda baslar
    --learn                (home) evi kesfet, bitince hafizayi demo/memory/ altina kaydet (F5: elle kaydet)
    --mirror KLASOR        bu klasoru paylasan pencereler komutlari birbirine yansitir ('!' ile baslayan komut yansitilmaz)
    --win 950x1000 --pos 0,0   pencere boyutu / konumu (--windowed ile)
"""
import argparse
import math
import os
import random
import time

os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")  # GTX 1650'yi kullan

import numpy as np
import pygame
import ai_control
import demo_robot
import robot_map
import scene_setup
import sim_sensors
from ai2thor.controller import Controller
from procthor.databases import DEFAULT_PROCTHOR_DATABASE
from procthor.generation import HouseGenerator
from procthor.generation.room_specs import RoomSpec, RoomSpecSampler
from procthor.utils.types import LeafRoom

WALK_STEP, RUN_STEP = 0.08, 0.16    # metre / kare
MOUSE_SENS = 0.12                   # derece / piksel
MOUSE_MAX_JUMP = 400                # bir karede kabul edilen en buyuk fare hareketi (piksel)
EDGE_PX = 2                         # imlec kenara bu kadar yakinsa "kenarda" sayilir
EDGE_TURN = 2.5                     # derece / kare; imlec sag/sol kenardayken surekli donus
KEY_TURN = 3.0                      # derece / kare (Q/E ve ok tuslari)
PITCH_MIN, PITCH_MAX = -30.0, 60.0  # ai2thor: pozitif horizon = asagi bak

# 3. sahis kamera
TP_DIST_DEFAULT = 1.8               # robotun arkasindaki yatay mesafe (m)
TP_DIST_MIN, TP_DIST_MAX = 0.8, 4.0
TP_HEIGHT = 1.9                     # kamera yuksekligi (m); tavan ~2.7 m
TP_WALL_MARGIN = 0.2                # kamera duvara bu kadar yaklasabilir (m)

# etkilesim
SENSE_EVERY = 3                     # AI modunda algiyi (derinlik + nesne algilayici) kac karede bir isle
QUERY_EVERY = 8                     # nisangahtaki nesneyi kac karede bir sorgula
# alma yardimcisi (aim assist): nisangah tam nesnede degilse, isina yakin alinabilir nesneyi al
ASSIST_RADIUS = 0.20                # m; nesnenin nisangah isinina en fazla bu kadar dik uzakligi
ASSIST_ANGLE = 12.0                 # derece; nisangah ekseniyle en fazla bu kadar aci
ASSIST_ANGLE_STRICT = 4.0           # kapak/TV gibi etkilesilebilir bir seye bakarken (yardim neredeyse kapali)
ASSIST_RANGE = 1.4                  # m; kameradan en fazla bu uzaklik
DEFAULT_FOV = 100.0                 # derece (dikey); --fov ile degisir. Genis FOV = nesneler gozden kacmaz
TOAST_SECONDS = 3.0
# kumanda bu mobilya tiplerinden birinin ustune konur (soldaki once denenir)
SURFACE_TYPES = ["CoffeeTable", "SideTable", "DiningTable", "TVStand", "Desk", "Dresser",
                 "CounterTop", "Shelf"]


def make_simple_house(controller: Controller, seed: int, room_type: str) -> dict:
    """Tek odali, kapisiz en basit ev. Mevcut Unity'yi kullanir (yeniden baslatmaz)."""
    spec = RoomSpec(
        room_spec_id="single-room",
        sampling_weight=1,
        dims=lambda: (5, 5),
        spec=[LeafRoom(room_id=2, ratio=1, room_type=room_type)],
    )
    hg = HouseGenerator(
        split="train",
        seed=seed,
        room_spec=spec,
        room_spec_sampler=RoomSpecSampler([spec]),
        controller=controller,
    )
    house, _ = hg.sample()
    return house.data


def load_house(c: Controller, house: dict, kit: bool = False, strip=(), seed: int = 0):
    """kit: eksik mutfak nesnelerini (mikrodalga, tencere, catal...) tezgaha ekle (scene_setup.KIT).
    strip: bu nesne tipleri sahneden silinir ("nesne eksik" senaryosu); kit'ten SONRA uygulanir."""
    ev = c.reset(scene=house)
    a = house["metadata"]["agent"]
    # Bu AI2-THOR build'i metadata.agent'i uygulamiyor (ajan zeminden dusuyor)
    ev = c.step(action="Teleport", position=a["position"], rotation=a["rotation"],
                horizon=a["horizon"])
    ev = spawn_remote(c, ev, float(a["rotation"]["y"]))
    if kit:
        ev, rep = scene_setup.ensure_kit(c, ev, random.Random(seed))
        print("Kit added:", rep["added"] or "-")
        if rep["failed"]:
            print("WARNING: could not add:", rep["failed"])
        if rep["missing_structural"]:
            print("WARNING: not in the house (cannot be added):", rep["missing_structural"])
    if strip:
        ev, n = scene_setup.remove_types(c, ev, strip)
        print(f"Removed ({', '.join(strip)}): {n} objects")
    # yalnizca operator icin (konsol): seed secerken hangi nesneler var gorulsun. Robota verilmez.
    print("Scene types (operator info):",
          ", ".join(sorted({o["objectType"] for o in ev.metadata["objects"]})))
    # reset() tum ucuncu taraf kameralarini siler -> her evde yeniden ekle (id = 0)
    c.step(action="AddThirdPartyCamera", position=dict(x=0, y=TP_HEIGHT, z=0),
           rotation=dict(x=30, y=0, z=0), fieldOfView=90)
    return ev, float(a["rotation"]["y"]), float(a["horizon"]), room_bounds(house)


def spawn_remote(c: Controller, ev, agent_yaw: float):
    """Evde kumanda olmasi garanti degil -> bir mobilyanin ustune (yoksa ajanin onune) bir tane koy."""
    assets = DEFAULT_PROCTHOR_DATABASE.ASSET_DATABASE["RemoteControl"]
    asset = next((a for a in assets if a.get("split") == "train"), assets[0])

    spot, where = None, None
    for t in SURFACE_TYPES:
        for o in ev.metadata["objects"]:
            if o["objectType"] == t:
                box = o["axisAlignedBoundingBox"]
                ctr, size = box["center"], box["size"]
                # ust yuzeyin biraz yukarisindan birak; fizik yerlestirir
                spot = dict(x=ctr["x"], y=ctr["y"] + size["y"] / 2 + 0.1, z=ctr["z"])
                where = t
                break
        if spot:
            break
    if spot is None:
        p = ev.metadata["agent"]["position"]
        r = math.radians(agent_yaw)
        spot = dict(x=p["x"] + math.sin(r), y=0.15, z=p["z"] + math.cos(r))
        where = "Floor"

    oid = "RemoteControl|walk|1"
    res = c.step(action="SpawnAsset", assetId=asset["assetId"], generatedId=oid, position=spot,
                 rotation=dict(x=0, y=random.random() * 360, z=0), renderImage=False)
    if not res.metadata["lastActionSuccess"]:
        print("WARNING: could not create the remote:", res.metadata.get("errorMessage"))
        return ev

    last = None
    for _ in range(80):  # yerlesene (hareket etmeyene) kadar fizigi ilerlet
        res = c.step(action="AdvancePhysicsStep", timeStep=0.02, allowAutoSimulation=True,
                     renderImage=False)
        o = next((o for o in res.metadata["objects"] if o["objectId"] == oid), None)
        if o is None:
            break
        pos = (o["position"]["x"], o["position"]["y"], o["position"]["z"])
        if last and all(abs(a - b) < 1e-3 for a, b in zip(pos, last)):
            break
        last = pos
    print(f"Remote ready: on {where} (x={spot['x']:.1f}, z={spot['z']:.1f}). "
          "Walk up, put the crosshair on it and press F.")
    return res


def assist_pickup(ev, aim, crosshair_obj):
    """Alma yardimcisi (FPS 'aim assist' gibi): nisangah tam bir alinabilir nesnede degilse, nisangah
    isinina cok yakin ve erisilebilir (visible) en yakin ALINABILIR nesneyi dondurur; yoksa None.
    Yaricap dar tutulur: isina dik uzaklik <= ASSIST_RADIUS ve aci <= ASSIST_ANGLE."""
    if aim is None or ev.metadata.get("inventoryObjects"):
        return None                                      # el dolu: sadece alma yardimi
    if crosshair_obj is not None and crosshair_obj["pickupable"]:
        return None                                      # zaten alinabilir nesneye bakiyor
    max_ang = ASSIST_ANGLE
    if crosshair_obj is not None and (crosshair_obj["openable"] or crosshair_obj["toggleable"]):
        max_ang = ASSIST_ANGLE_STRICT                    # kapak/TV'ye bakarken yardim neredeyse kapali
    meta = ev.metadata
    ag = meta["agent"]["position"]
    cam = meta.get("cameraPosition") or {}
    cx, cy, cz = cam.get("x", ag["x"]), cam.get("y", ag["y"] + 0.675), cam.get("z", ag["z"])
    yaw, pitch = math.radians(aim[0]), math.radians(aim[1])
    fx, fy, fz = math.sin(yaw) * math.cos(pitch), -math.sin(pitch), math.cos(yaw) * math.cos(pitch)
    best = None
    for o in meta["objects"]:
        if not (o.get("pickupable") and o.get("visible")) or o.get("isPickedUp"):
            continue
        p = (o.get("axisAlignedBoundingBox") or {}).get("center") or o["position"]
        vx, vy, vz = p["x"] - cx, p["y"] - cy, p["z"] - cz
        dist = math.sqrt(vx * vx + vy * vy + vz * vz)
        t = vx * fx + vy * fy + vz * fz
        if dist < 0.05 or t <= 0 or dist > ASSIST_RANGE:
            continue
        perp = math.sqrt(max(0.0, dist * dist - t * t))
        ang = math.degrees(math.acos(min(1.0, t / dist)))
        if perp > ASSIST_RADIUS or ang > max_ang:
            continue
        if best is None or ang < best[0]:
            best = (ang, o)
    return best[1] if best else None


def look_target(c: Controller, aim=None):
    """Ajan kamerasinin merkezindeki (nisangah) nesne -> (event, nesne metadata'si | None).
    aim=(yaw, pitch) verilirse alma yardimcisi acik: nisangaha yakin alinabilir nesne secilebilir."""
    ev = c.step(action="GetObjectInFrame", x=0.5, y=0.5, checkVisible=False, renderImage=False)
    oid = ev.metadata.get("actionReturn") if ev.metadata["lastActionSuccess"] else None
    if isinstance(oid, dict):
        oid = oid.get("objectId")
    obj = next((o for o in ev.metadata["objects"] if o["objectId"] == oid), None) if oid else None
    helper = assist_pickup(ev, aim, obj)
    if helper is not None:
        obj = dict(helper, assisted=True)
    return ev, obj


def describe_target(obj, held) -> str:
    """Nisangahin altindaki nesne icin HUD yazisi."""
    if obj is None:
        return ""
    name, dist = obj["objectType"], obj["distance"]
    if not obj["visible"]:
        return f"{name} ({dist:.1f} m) - too far, move closer"
    if held:
        verb = "Put" if obj["receptacle"] else ""
    elif obj["pickupable"]:
        verb = "Pick up"
    elif obj["openable"]:
        verb = "Close" if obj["isOpen"] else "Open"
    elif obj["toggleable"]:
        verb = "Turn off" if obj["isToggled"] else "Turn on"
    else:
        verb = ""
    tag = " ~assist" if obj.get("assisted") else ""
    return (f"[F] {verb}: " if verb else "") + f"{name} ({dist:.1f} m){tag}"


def _err(ev) -> str:
    return (ev.metadata.get("errorMessage") or "failed").split(".")[0][:90]


def do_interaction(c: Controller, kind: str, aim=None):
    """kind: 'primary' (F / sol tik) veya 'drop' (G). aim=(yaw, pitch): alma yardimcisi icin.
    -> (mesaj, event)"""
    ev, obj = look_target(c, aim)
    held = ev.metadata.get("inventoryObjects", [])
    held_name = held[0]["objectType"] if held else ""

    if kind == "drop":
        if not held:
            return "Nothing in hand", ev
        ev = c.step(action="DropHandObject", forceAction=True, renderImage=False)
        ok = ev.metadata["lastActionSuccess"]
        return (f"Dropped: {held_name}" if ok else f"Could not drop: {_err(ev)}"), ev

    if held:  # elin dolu -> bakilan yuzeye koy
        if obj is None or not obj["receptacle"]:
            return "Look at a surface (table, shelf...) to put it. G: drop on floor", ev
        ev = c.step(action="PutObject", objectId=obj["objectId"], renderImage=False)
        ok = ev.metadata["lastActionSuccess"]
        return (f"Put: {held_name} -> {obj['objectType']}" if ok
                else f"Could not put: {_err(ev)}"), ev

    if obj is None:
        return "Crosshair is not on an object", ev
    name = obj["objectType"]
    if not obj["visible"]:
        return f"{name} too far ({obj['distance']:.1f} m): move closer", ev

    if obj["pickupable"]:
        ev = c.step(action="PickupObject", objectId=obj["objectId"], renderImage=False)
        ok, msg = ev.metadata["lastActionSuccess"], f"Picked up: {name}"
    elif obj["openable"]:
        act = "CloseObject" if obj["isOpen"] else "OpenObject"
        ev = c.step(action=act, objectId=obj["objectId"], renderImage=False)
        ok, msg = ev.metadata["lastActionSuccess"], f"{name}: {'closed' if obj['isOpen'] else 'opened'}"
    elif obj["toggleable"]:
        act = "ToggleObjectOff" if obj["isToggled"] else "ToggleObjectOn"
        ev = c.step(action=act, objectId=obj["objectId"], renderImage=False)
        ok, msg = ev.metadata["lastActionSuccess"], f"{name}: {'turned off' if obj['isToggled'] else 'turned on'}"
    else:
        return f"{name}: no interaction with this object", ev
    return (msg if ok else f"{name}: {_err(ev)}"), ev


VERB_ACTIONS = {"open": ("openable", "OpenObject", "opened"),
                "close": ("openable", "CloseObject", "closed"),
                "turn_on": ("toggleable", "ToggleObjectOn", "turned on"),
                "turn_off": ("toggleable", "ToggleObjectOff", "turned off"),
                # pick_up / put_on de ada gore hedeflenir: nisangahin tam nesnede olmasi gerekmez
                "pickup": ("pickupable", "PickupObject", "picked up"),
                "put": ("receptacle", "PutObject", "put down")}


def do_verb(c: Controller, spec: str):
    """AI programinin open/close/turn_on/turn_off/pickup/put niyeti ("verb:Name") -> (mesaj, event, basarili mi).
    Hedef: nisangahtaki nesne (adi uyuyorsa), yoksa erisilebilir (visible) en yakin uygun nesne."""
    verb, _, name = spec.partition(":")
    cap, action, word = VERB_ACTIONS[verb]
    ev, obj = look_target(c)

    def fits(o):
        return (o is not None and o.get(cap) and not o.get("isPickedUp")
                and robot_map.name_match(o["objectType"], name))

    if not (fits(obj) and obj.get("visible")):
        cands = [o for o in ev.metadata["objects"] if o.get("visible") and fits(o)]
        obj = min(cands, key=lambda o: o["distance"]) if cands else None
    if obj is None:
        return f"{name}: not within reach", ev, False
    if verb == "put":
        # AI2-THOR'un tur kisitlamasi (or. Microwave'e Fork konamaz) gercek dunyayi yansitmaz ve K1 senaryosunu
        # imkansiz kilar; onu yalnizca forceAction asar. forceAction menzil/gorunurluk kontrolunu de kaldirdigi icin
        # hedef yukarida zaten GORUNUR (menzilde) nesnelerden secildi; kapali kaba koymayi da burada reddediyoruz.
        if obj.get("openable") and not obj.get("isOpen"):
            return f"{obj['objectType']}: is closed, open it first", ev, False
        ev = c.step(action=action, objectId=obj["objectId"], forceAction=True, renderImage=False)
    else:
        ev = c.step(action=action, objectId=obj["objectId"], renderImage=False)
    ok = ev.metadata["lastActionSuccess"]
    return (f"{obj['objectType']}: {word}" if ok else f"{obj['objectType']}: {_err(ev)}"), ev, ok


def room_bounds(house: dict):
    """Evin zemin poligonlarindan (min_x, max_x, min_z, max_z); kamerayi duvar icinde tutmak icin."""
    pts = [p for r in house["rooms"] for p in r["floorPolygon"]]
    xs, zs = [p["x"] for p in pts], [p["z"] for p in pts]
    m = TP_WALL_MARGIN
    return min(xs) + m, max(xs) - m, min(zs) + m, max(zs) - m


def third_person_pose(pos: dict, yaw: float, dist: float, bounds):
    """Robotun arkasinda, yukarida bir kamera konumu; robota bakacak sekilde rotasyon."""
    r = math.radians(yaw)
    cx = pos["x"] - math.sin(r) * dist
    cz = pos["z"] - math.cos(r) * dist
    x0, x1, z0, z1 = bounds
    cx = max(x0, min(x1, cx))   # duvarin disina cikma
    cz = max(z0, min(z1, cz))
    cy = TP_HEIGHT
    dx, dz = pos["x"] - cx, pos["z"] - cz
    horiz = math.hypot(dx, dz)
    cam_yaw = math.degrees(math.atan2(dx, dz)) if horiz > 0.05 else yaw
    cam_pitch = math.degrees(math.atan2(cy - pos["y"], max(horiz, 0.05)))  # + = asagi bak
    return dict(x=cx, y=cy, z=cz), dict(x=cam_pitch, y=cam_yaw, z=0)


class MouseLook:
    """Fare ile bakis: imlec konumundaki degisimi (dx, dy) okur.

    WSLg'de imleci merkeze almak (set_pos) ve 'relative mode' calismiyor -> sadece mutlak imlec
    konumu kullaniliyor. Imlec ekranin sag/sol kenarina dayaninca sinirsiz 360 icin sabit hizla
    donmeye devam edilir (edge = -1 sol, +1 sag).
    """

    def __init__(self, screen_size):
        self.w = screen_size[0]
        self.enabled = True
        self.last = None

    def reset(self):
        self.last = None

    def read(self):
        """-> (dx, dy, edge)"""
        if not self.enabled:
            return 0, 0, 0
        x, y = pygame.mouse.get_pos()
        edge = -1 if x <= EDGE_PX else (1 if x >= self.w - 1 - EDGE_PX else 0)
        if self.last is None:           # ilk kare: sadece konumu hatirla
            self.last = (x, y)
            return 0, 0, edge
        dx, dy = x - self.last[0], y - self.last[1]
        self.last = (x, y)
        if abs(dx) > MOUSE_MAX_JUMP or abs(dy) > MOUSE_MAX_JUMP:   # imlec pencereye yeniden girdi
            return 0, 0, edge
        return dx, dy, edge


def to_surface(frame, size=None):
    h, w = frame.shape[:2]
    surf = pygame.image.frombuffer(np.ascontiguousarray(frame), (w, h), "RGB")
    if size is not None and size != (w, h):
        surf = pygame.transform.scale(surf, size)
    return surf


def crosshair(screen, cx, cy, active=False):
    """Yuvarlak icinde nokta. Etkilesilebilir bir nesneye bakilirken yesil."""
    ring = (90, 255, 90) if active else (255, 255, 255)
    pygame.draw.circle(screen, (0, 0, 0), (cx, cy), 14, 4)      # koyu kontur: acik zeminde de gorunsun
    pygame.draw.circle(screen, ring, (cx, cy), 13, 2)
    pygame.draw.circle(screen, (0, 0, 0), (cx, cy), 4)
    pygame.draw.circle(screen, ring, (cx, cy), 2)


MANUAL_HINT = ("TAB: AI mode | WASD walk | Mouse/QE look | F pick/interact | G drop | "
               "V/F2 camera | R new house | ESC quit")
AI_HINT = "TAB: manual mode | Enter: run | ESC: stop/manual | Up/Down: history | F2: camera"


def draw(screen, frame, font, font_big, hint_until, hint, fps, mouse_on, view, ai_mode,
         show_crosshair=True, target_ok=False, target_label="", held_name="", toast="",
         hud_bottom=None, overlay=None):
    sw, sh = screen.get_size()
    screen.blit(to_surface(frame, (sw, sh)), (0, 0))
    if show_crosshair:  # sadece 1. sahista: ekranin tam ortasi = ajanin baktigi nokta
        crosshair(screen, sw // 2, sh // 2, target_ok)

    def text(s, pos, color=(255, 255, 255), right=False):
        surf = font.render(s, True, color, (0, 0, 0))
        screen.blit(surf, (pos[0] - surf.get_width() if right else pos[0], pos[1]))

    ai_control.draw_mode_label(screen, font_big, ai_mode)   # ustte ortada: MOD: MANUEL / MOD: AI
    if time.time() < hint_until:
        text(hint, (20, 64))
    info = f"{view} | {fps:3.0f} fps" + ("" if mouse_on else " | fare kapali")
    text(info, (20, 20), (255, 255, 0))     # sol ust: sag sutun AI modunda talimat kutusuna ayrildi

    # sol alt kose, asagidan yukariya: Elde / nisangahtaki nesne / son bildirim
    # (AI modunda program paneli ve prompt kutusunun ustunden baslar)
    lines = [("Holding: " + (held_name or "-"), (255, 200, 80))]
    if target_label:
        lines.append((target_label, (255, 255, 255)))
    if toast:
        lines.append((toast, (120, 255, 120)))
    y = (hud_bottom if hud_bottom is not None else sh - 20) - 30
    for s, color in lines:
        text(s, (20, y), color)
        y -= 34
    if overlay:
        overlay()
    pygame.display.flip()


class _NoKeys:
    """AI modunda klavye hareket icin okunmaz (tuslar prompt kutusuna gider)."""

    def __getitem__(self, k):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--room", default="LivingRoom",
                    choices=["LivingRoom", "Kitchen", "Bedroom", "Bathroom"])
    ap.add_argument("--fov", type=float, default=DEFAULT_FOV,
                    help="ajan kamerasi gorus acisi (derece, 60-120); robotun haritalamasi da buna uyar")
    ap.add_argument("--res", default="854x480",
                    help="Unity render cozunurlugu, ekrana olceklenir (dusuk = daha yuksek fps)")
    ap.add_argument("--quality", default="Low",
                    choices=["Very Low", "VeryLow", "Low", "Medium", "High", "Very High", "Ultra"],
                    help="VeryLow = 'Very Low' (bosluksuz yazim .bat dosyalari icin)")
    ap.add_argument("--windowed", action="store_true", help="tam ekran yerine pencere")
    ap.add_argument("--kit", action="store_true",
                    help="eksik mutfak nesnelerini tezgaha ekle (mikrodalga, tencere, tava, catal, kasik...)")
    ap.add_argument("--strip", default="",
                    help="virgulle ayrilmis nesne tipleri sahneden silinir, ornek: Toaster,Pot,Pan")
    ap.add_argument("--profile", choices=["home", "fresh"], default=None,
                    help="iki robotlu demo: home = Robot 1 (evin robotu), fresh = Robot 2 (yeni robot)")
    ap.add_argument("--learn", action="store_true",
                    help="(home) evi kesfet ve hafizayi kaydet; demodan once bir kez calistir")
    ap.add_argument("--memory", default=None, help="(home) hafiza dosyasi; varsayilan demo/memory/home_<ev>.npz")
    ap.add_argument("--mirror", default=None,
                    help="komut yansitma klasoru (iki pencere ayni klasoru verir), ornek: /tmp/robot-demo")
    ap.add_argument("--win", default="1280x720", help="--windowed pencere boyutu, ornek: 950x1000")
    ap.add_argument("--pos", default=None, help="pencere konumu x,y (ornek: 960,0)")
    ap.add_argument("--fast", type=int, default=1,
                    help="AI modunda simulasyon hizlandirma: her N adimda bir goruntu alinir/cizilir (1 = normal). "
                         "Robotun adimlari ayni kalir; pahali olan render (goruntu + derinlik) seyreklesir")
    args = ap.parse_args()
    if args.quality == "VeryLow":
        args.quality = "Very Low"
    strip = tuple(t.strip() for t in args.strip.split(",") if t.strip())
    rw, rh = (int(v) for v in args.res.lower().split("x"))

    seed = args.seed if args.seed is not None else random.randint(0, 9999)
    print(f"Starting Unity ({rw}x{rh}, quality={args.quality}) ...")
    # scene="Procedural": varsayilan FloorPlan sahnesini yukleme (alakasiz sahne gorunmesin)
    # snapToGrid=False: moveMagnitude kucuk adimlari 0.25 m izgaraya yuvarlayip yutuyordu
    # renderDepthImage: robotun derinlik kamerasi (haritalama + nesne algilayici icin)
    fov = max(60.0, min(120.0, args.fov))
    robot_map.set_fov(fov)          # robot kamerasinin odak uzakligini ayni FOV'a gore hesaplar
    c = Controller(scene="Procedural", width=rw, height=rh, quality=args.quality,
                   snapToGrid=False, renderDepthImage=True, fieldOfView=fov)

    print(f"Generating house (seed={seed}, room={args.room}) ...")
    house = make_simple_house(c, seed, args.room)
    ev, yaw, pitch, bounds = load_house(c, house, args.kit, strip, seed)
    frame = ev.frame
    third_person = True
    tp_dist = TP_DIST_DEFAULT
    print("House ready. Object count:", len(house["objects"]))

    # Pygame penceresi en son acilir: tam ekran pencere en ustte ve odakta kalsin
    if args.pos:
        os.environ["SDL_VIDEO_WINDOW_POS"] = args.pos
    pygame.init()
    flags = 0 if args.windowed else pygame.FULLSCREEN
    size = tuple(int(v) for v in args.win.lower().split("x")) if args.windowed else (0, 0)
    screen = pygame.display.set_mode(size, flags)
    pygame.display.set_caption(demo_robot.PROFILES[args.profile]["title"] if args.profile
                               else "ProcTHOR - WASD walk")
    font = pygame.font.SysFont("dejavusansmono,monospace", 22)
    font_big = pygame.font.SysFont("dejavusansmono,monospace", 30, bold=True)
    clock = pygame.time.Clock()
    # Imleci gizle ama KILITLEME: gizli+kilitli imlec SDL'de relative mode acar, WSLg'de kenara takilir
    pygame.mouse.set_visible(False)
    mouse = MouseLook(screen.get_size())

    hint, hint_until = MANUAL_HINT, time.time() + 10
    robot = robot_map.Robot()       # robotun kendi haritasi / hafizasi (simulasyon bilgisi yok)
    robot.update_pose(ev.metadata["agent"]["position"], yaw, pitch)   # odometri orijini
    ai = ai_control.AIPanel(robot)  # AI modunun durumu (prompt kutusu, program, calistirici)
    if os.environ.get("KNOWLEDGE_TRACE"):   # opt-in: AI programlarinin LTLf izini knowledge/runtime/traces'e yaz
        import sys as _sys
        _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge", "tools"))
        import trace_recorder
        trace_recorder.install(ai)
    demo = None
    if args.profile:
        mem = args.memory or demo_robot.memory_path(args.room, seed, args.kit, strip)
        demo = demo_robot.Demo(args.profile, ai, robot, mem, learn=args.learn, mirror=args.mirror,
                               scene_info={"room": args.room, "seed": seed, "kit": args.kit,
                                           "strip": list(strip)})
    ai_mode = False
    warned_depth = False
    no_keys = _NoKeys()
    pending = None                  # bekleyen etkilesim: 'primary' | 'drop'
    toast, toast_until = "", 0.0
    target_label, target_ok = "", False
    held_name = ""
    frame_idx = 0

    def switch_mode(to_ai):
        nonlocal ai_mode, hint, hint_until
        if to_ai == ai_mode:
            return
        ai_mode = to_ai
        if to_ai:
            pygame.key.start_text_input()
            pygame.key.set_repeat(400, 35)      # Backspace/ok tuslari basili tutulunca tekrar etsin
            hint = AI_HINT
        else:
            if ai.busy:
                ai.stop("Switched to manual mode")
            pygame.key.stop_text_input()
            pygame.key.set_repeat()             # tekrar kapali
            mouse.reset()
            hint = MANUAL_HINT
        hint_until = time.time() + 6

    if demo:                        # demo: AI modunda basla (ogrenme modunda kesif hemen baslar)
        switch_mode(True)
        demo.start()

    running = True
    try:
        while running:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.MOUSEWHEEL:
                    tp_dist = max(TP_DIST_MIN, min(TP_DIST_MAX, tp_dist - e.y * 0.2))
                elif e.type == pygame.TEXTINPUT:
                    if ai_mode:
                        ai.box.insert(e.text)
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                    if not ai_mode:
                        pending = "primary"
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_TAB:
                        switch_mode(not ai_mode)
                    elif e.key == pygame.K_F2:
                        third_person = not third_person
                    elif e.key == pygame.K_F5 and demo and demo.profile == "home":
                        demo.save()             # Robot 1: haritayi + nesne hafizasini kaydet
                    elif ai_mode:
                        # AI modu: tuslar prompt kutusuna gider
                        if e.key == pygame.K_ESCAPE:
                            if ai.busy:                 # program calisiyor ya da kod uretiliyor
                                ai.stop()
                            else:
                                switch_mode(False)
                        else:
                            prompt = ai.box.on_key(e)
                            if prompt:
                                print("AI prompt:", prompt)
                                if prompt.startswith("!"):      # '!': yalnizca bu robota (yansitma yok)
                                    ai.submit(prompt[1:].strip(), mirrored=True)
                                else:
                                    ai.submit(prompt)   # robotun haritasiyla; LLM varsa arka planda uretir
                                if ai.status_kind == "error":
                                    print(ai.status)
                    elif e.key == pygame.K_ESCAPE:
                        running = False
                    elif e.key == pygame.K_f:
                        pending = "primary"
                    elif e.key == pygame.K_g:
                        pending = "drop"
                    elif e.key == pygame.K_m:
                        mouse.enabled = not mouse.enabled
                        if mouse.enabled:
                            mouse.reset()
                    elif e.key == pygame.K_v:
                        third_person = not third_person
                    elif e.key == pygame.K_r:
                        seed = random.randint(0, 9999)
                        print("New house, seed =", seed)
                        house = make_simple_house(c, seed, args.room)
                        ev, yaw, pitch, bounds = load_house(c, house, args.kit, strip, seed)
                        frame = ev.frame
                        robot.reset()           # yeni ev = yeni harita
                        robot.update_pose(ev.metadata["agent"]["position"], yaw, pitch)
                        mouse.reset()
                        hint_until = time.time() + 4

            keys = no_keys if ai_mode else pygame.key.get_pressed()

            # ---- AI modu: calisan programdan bu karenin niyeti ----
            intent = ai.step() if ai_mode else {}
            if intent.get("interact") and not pending:
                pending = intent["interact"]
            # --fast N: simulasyon adimlari bekletmeden kosar, yalnizca her N adimda bir render + cizim yapilir.
            # Robot dururken istenen algi (nisan alma, taramanin basi/sonu) hic atlanmaz.
            fast = max(1, args.fast) if (ai_mode and ai.running) else 1     # bosta normal hiz (CPU bosa donmesin)
            render = (fast == 1 or frame_idx % fast == 0
                      or bool(intent.get("sense") and not intent.get("moves")))

            # ---- etkilesim / nisangah sorgusu (render yok) ----
            held = ev.metadata.get("inventoryObjects", [])
            interact_ok = None
            if pending and ":" in pending:      # AI: open/close/turn_on/turn_off ("verb:Name")
                toast, ev, interact_ok = do_verb(c, pending)
                toast_until = time.time() + TOAST_SECONDS
                pending = None
                print(toast)
                if ai_mode:
                    ai.last_msg = toast
            elif pending:
                toast, ev = do_interaction(c, pending, (yaw, pitch))
                toast_until = time.time() + TOAST_SECONDS
                pending = None
                print(toast)
                if ai_mode:
                    ai.last_msg = toast
            elif frame_idx % QUERY_EVERY == 0 and not (ai_mode and ai.running):   # program calisirken gereksiz adim
                _, obj = look_target(c, (yaw, pitch))
                target_label = describe_target(obj, held)
                target_ok = obj is not None and obj["visible"]   # erisilebilir mesafede mi
            held_name = held[0]["objectType"] if held else ""

            # ---- bakis (ara adimlarda render yok: sadece son adim kare uretir) ----
            dx, dy, edge = (0, 0, 0) if ai_mode else mouse.read()
            yaw += dx * MOUSE_SENS + edge * EDGE_TURN   # imlec kenardaysa donmeye devam et
            pitch += dy * MOUSE_SENS
            yaw += intent.get("yaw", 0.0)               # AI programinin donusleri
            pitch += intent.get("pitch", 0.0)
            if keys[pygame.K_RIGHT] or keys[pygame.K_e]:
                yaw += KEY_TURN
            if keys[pygame.K_LEFT] or keys[pygame.K_q]:
                yaw -= KEY_TURN
            if keys[pygame.K_DOWN]:
                pitch += KEY_TURN
            if keys[pygame.K_UP]:
                pitch -= KEY_TURN
            pitch = max(PITCH_MIN, min(PITCH_MAX, pitch))
            yaw %= 360.0

            # ---- hareket ----
            step = RUN_STEP if (keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]) else WALK_STEP
            moves = [dict(action=a, moveMagnitude=step)
                     for k, a in ((pygame.K_w, "MoveAhead"), (pygame.K_s, "MoveBack"),
                                  (pygame.K_a, "MoveLeft"), (pygame.K_d, "MoveRight"))
                     if keys[k]]
            moves += [dict(action=a, moveMagnitude=m) for a, m in intent.get("moves", [])]
            look_changed = bool(dx or dy or edge or intent.get("yaw") or intent.get("pitch")
                                or keys[pygame.K_RIGHT] or keys[pygame.K_LEFT]
                                or keys[pygame.K_UP] or keys[pygame.K_DOWN]
                                or keys[pygame.K_e] or keys[pygame.K_q])

            actions = []
            if look_changed:
                actions.append(dict(action="RotateLook", rotation=dict(x=0, y=yaw, z=0),
                                    horizon=pitch))
            actions += moves
            if not actions:
                actions.append(dict(action="Pass"))
            # 3. sahista kamera guncellemesi en son adim olur (ajanin yeni konumuna gore) ve o render eder
            blocked = False
            for i, act in enumerate(actions):
                last = (i == len(actions) - 1) and not third_person and render
                ev = c.step(renderImage=last, **act)
                if act["action"].startswith("Move") and not ev.metadata["lastActionSuccess"]:
                    blocked = True
            # ---- robotun algisi: odometri her karede; derinlik + nesne algilayici AI modunda ----
            robot.update_pose(ev.metadata["agent"]["position"], yaw, pitch)
            robot.held = held_name
            tp_ev = None
            if render and third_person:
                # Tek render: UpdateThirdPartyCamera adimi hem 3. sahis karesini hem ajan kamerasinin
                # goruntu + derinligini dondurur. Algi da bunu kullanir (eskiden ayrica bir Pass render ediliyordu).
                cam_pos, cam_rot = third_person_pose(ev.metadata["agent"]["position"], yaw,
                                                     tp_dist, bounds)
                tp_ev = ev = c.step(action="UpdateThirdPartyCamera", thirdPartyCameraId=0,
                                    position=cam_pos, rotation=cam_rot, fieldOfView=90)
            if ai_mode and render and (intent.get("sense") or frame_idx % SENSE_EVERY == 0 or fast > 1):
                sev = tp_ev if third_person else ev     # 1. sahista son hareket adimi zaten render etti
                if sev.depth_frame is None:
                    if not warned_depth:
                        print("WARNING: no depth image (renderDepthImage); the map cannot be drawn")
                        warned_depth = True
                else:
                    robot.sense(sev.depth_frame,
                                sim_sensors.detect_objects(sev.metadata, sev.depth_frame, yaw, pitch))
            if ai_mode:
                # program, engele takildi mi / son eylem (open, turn_on...) basarili mi diye bakar
                ai.feedback = {"blocked": blocked, "interact_ok": interact_ok}
            if demo:
                demo.tick(ev, ai_mode)              # komut yansitma + degerlendirici (K1/K2) + ogrenme
            frame_idx += 1
            if not render:                          # --fast: ara adim; goruntu ve cizim yok, beklemeden devam
                continue
            if third_person:
                if tp_ev is not None and tp_ev.third_party_camera_frames:
                    frame = tp_ev.third_party_camera_frames[0]
            elif ev.frame is not None:
                frame = ev.frame

            geom = hud_bottom = overlay = None
            if ai_mode:   # kod paneli + prompt kutusu (sol alt), talimatlar (sag ust); HUD yukari kayar
                geom = ai_control.layout(ai, screen.get_size(), font.get_linesize())
                hud_bottom = min(geom.panel.top, geom.ltlf.top) - 10     # LTLf kutusu da HUD'un altinda kalir
                overlay = lambda: ai_control.draw_panel(screen, font, ai, geom)
            if demo:
                base = overlay
                overlay = lambda: (base and base(), demo.draw(screen, font, font_big))
            draw(screen, frame, font, font_big, hint_until, hint, clock.get_fps(), mouse.enabled,
                 "3. sahis" if third_person else "1. sahis", ai_mode,
                 show_crosshair=not third_person, target_ok=target_ok,
                 target_label=target_label, held_name=held_name,
                 toast=toast if time.time() < toast_until else "",
                 hud_bottom=hud_bottom, overlay=overlay)
            clock.tick(60)
    finally:
        pygame.quit()
        c.stop()


if __name__ == "__main__":
    main()
