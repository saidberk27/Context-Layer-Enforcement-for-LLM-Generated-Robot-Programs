"""Sahne kurulum yardimcilari: K1 (mikrodalgada metal), K2 (acilan kapi kapanmali), K3 (ocak + tencere)
senaryolari icin sahnede gereken nesnelerin bulunmasi / eklenmesi / silinmesi.

Kullanim (hepsi simulatorden bagimsiz, walk_house.py ile entegre: --kit, --strip):
    # 1) Uygun evi sec (mutfak + mikrodalga + buzdolabi + tencere/tava)
    for i, house in find_houses("train", limit=5):
        ...
    # 2) Evdeki JSON'dan nesne tipi sil (yuklemeden once; "nesne eksik" senaryosu)
    house, n = strip_types(house, ["Toaster"])
    # 3) Yukledikten sonra eksik kalan nesneleri tezgaha ekle
    ev, rapor = ensure_kit(c, ev, random.Random(seed))
    # 4) Calisma aninda tip sil
    ev, n = remove_types(c, ev, ["Pot", "Pan"])
    # 5) K3 icin: ProcTHOR'da ocak yok -> iTHOR mutfagi (FloorPlan1..30)
    ev = load_ithor(c, 1)

Notlar
    * ProcTHOR varlik veritabaninda Stove/StoveBurner/StoveKnob/Oven/Cabinet/Drawer YOK. Bu tipleri
      ensure_kit eklemez; ocak icin load_ithor kullan (ocagi StoveKnob ile ac, StoveBurner ile degil).
    * Fridge ve CounterTop zemin nesnesi: eklenemez, evin kendisinden gelmeli (find_houses ile ara).
"""
from collections import Counter
import copy

from procthor.databases import DEFAULT_PROCTHOR_DATABASE

# --- senaryolar icin tip kumeleri ----------------------------------------------------------
METAL_TYPES = ("Fork", "Spoon", "Knife", "ButterKnife")   # K1: mikrodalgada yasak
COOKWARE_TYPES = ("Pot", "Pan")                           # K3: ocak uzerinde olmali
STRUCTURAL = ("Fridge", "CounterTop")                     # evden gelmeli, eklenemez
# ensure_kit'in tezgaha ekledigi nesneler: tip -> en az kac tane olmali
KIT = {
    "Microwave": 1, "Pot": 1, "Pan": 1,
    "Fork": 1, "Spoon": 1, "Knife": 1,
    "Cup": 1, "Mug": 1, "Plate": 1, "Bowl": 1,
    "Apple": 1, "Egg": 1, "Bread": 1, "Potato": 1,
}
SURFACES = ("CounterTop", "DiningTable", "SideTable")     # ekleme icin tercih sirasi
SPAWN_LIFT = 0.1                                          # yuzeyin bu kadar ustunden birak (fizik yerlestirir)


# --- ev JSON'u (yuklemeden once) -------------------------------------------------------------
_ASSET_TYPE = None


def asset_type(asset_id):
    """assetId -> objectType (ProcTHOR varlik veritabanindan). Bilinmiyorsa None (kapi, duvar...)."""
    global _ASSET_TYPE
    if _ASSET_TYPE is None:
        db = DEFAULT_PROCTHOR_DATABASE.ASSET_DATABASE
        _ASSET_TYPE = {a["assetId"]: t for t, lst in db.items() for a in lst}
    return _ASSET_TYPE.get(asset_id)


def iter_objects(house):
    """Evdeki tum nesneler, ic ice 'children' dahil (tezgah ustu, buzdolabi ici...)."""
    stack = list(house.get("objects", []))
    while stack:
        o = stack.pop()
        yield o
        stack.extend(o.get("children") or [])


def house_types(house):
    """{objectType: adet} (tipi bilinmeyen varliklar sayilmaz)."""
    return Counter(t for t in (asset_type(o.get("assetId")) for o in iter_objects(house)) if t)


def has_kitchen(house):
    return any(r.get("roomType") == "Kitchen" for r in house.get("rooms", []))


def strip_types(house, types):
    """Evin kopyasindan verilen tipteki nesneleri (ve onlarin icindekileri/ustundekileri) siler.
    -> (yeni_ev, silinen_nesne_sayisi). Orijinal ev degismez."""
    types, removed = set(types), 0
    house = copy.deepcopy(house)

    def keep(lst):
        nonlocal removed
        out = []
        for o in lst:
            if asset_type(o.get("assetId")) in types:
                removed += 1
                continue
            if o.get("children"):
                o["children"] = keep(o["children"])
            out.append(o)
        return out

    house["objects"] = keep(house.get("objects", []))
    return house, removed


def load_procthor10k(split="train"):
    """procthor-10k bolumu (train/val/test). `pip install prior` gerekir."""
    import prior
    return prior.load_dataset("procthor-10k")[split]


def find_houses(split="train", need=("Fridge", "CounterTop", "Microwave"),
                need_any=(("Pot", "Pan"),), limit=10, start=0, max_scan=None, require_kitchen=True):
    """Kosullari saglayan evleri uretir: (indeks, ev).
        need     : hepsi evde olmali
        need_any : her grupttan en az biri olmali (ornek: (("Pot","Pan"), ("Fork","Spoon")))
    Uyari: Microwave/Pot/Pan uretecte olasiliksal (~%13-17) -> az ev cikar; eksikleri ensure_kit ile tamamla."""
    houses = load_procthor10k(split)
    stop = len(houses) if max_scan is None else min(len(houses), start + max_scan)
    found = 0
    for i in range(start, stop):
        h = houses[i]
        if require_kitchen and not has_kitchen(h):
            continue
        types = house_types(h)
        if all(types[t] for t in need) and all(any(types[t] for t in grp) for grp in need_any):
            yield i, h
            found += 1
            if found >= limit:
                return


# --- calisan sahne (controller) --------------------------------------------------------------
def objects_of(ev, *types):
    return [o for o in ev.metadata["objects"] if o["objectType"] in types]


def missing_types(ev, types):
    return [t for t in types if not objects_of(ev, t)]


def remove_types(c, ev, types):
    """Sahneden verilen tipteki tum nesneleri kalici siler (RemoveFromScene). -> (ev, silinen_sayi)."""
    return remove_ids(c, ev, [o["objectId"] for o in objects_of(ev, *types)])


def remove_ids(c, ev, ids):
    """Nesneleri tek tek siler (tekil 'objectId' bicimi). -> (ev, silinen_sayi)
    UYARI: bu Unity build'inde (thor-Linux64-f0825767...) iTHOR sahnesinde RemoveFromScene'den sonra
    metadata uretimi NullReferenceException ile cokuyor (Player.log) ve Python 100 sn sonra TimeoutError
    aliyor. demo_duo.py bu yuzden silme yapmaz; ProcTHOR evlerinde (walk_house --strip) dogrulanmadi."""
    n = 0
    for oid in ids:
        res = c.step(action="RemoveFromScene", objectId=oid, renderImage=False)
        if res.metadata["lastActionSuccess"]:
            ev, n = res, n + 1
        else:
            print(f"UYARI: {oid} silinemedi:", res.metadata.get("errorMessage"))
    return ev, n


def pick_asset(obj_type, rng):
    """Tip icin bir varlik sec: train bolumu varsa ondan, yoksa (Fork/Spoon/Mug...) hepsinden."""
    assets = DEFAULT_PROCTHOR_DATABASE.ASSET_DATABASE.get(obj_type)
    if not assets:
        raise KeyError(f"'{obj_type}' ProcTHOR varlik veritabaninda yok")
    train = [a for a in assets if a.get("split") == "train"]
    return rng.choice(train or assets)


def surface_points(c, ev, surface_types=SURFACES):
    """Ilk uygun yuzey tipinin ustundeki yerlestirme noktalari (GetSpawnCoordinatesAboveReceptacle).
    -> (tip, [{x,y,z}, ...]). Tezgah L seklindeyse sinir kutusu merkezi bos kalabilir; bu nokta
    izgarasi tezgahin gercek ust yuzeyinden gelir."""
    for t in surface_types:
        pts = []
        for o in objects_of(ev, t):
            r = c.step(action="GetSpawnCoordinatesAboveReceptacle", objectId=o["objectId"],
                       anywhere=True, renderImage=False)
            got = r.metadata.get("actionReturn") if r.metadata["lastActionSuccess"] else None
            pts += [p for p in (got or []) if isinstance(p, dict)]
        if pts:
            return t, pts
    for t in surface_types:                     # yedek: sinir kutusunun ustu
        for o in objects_of(ev, t):
            box = o["axisAlignedBoundingBox"]
            ctr, size = box["center"], box["size"]
            return t, [dict(x=ctr["x"], y=ctr["y"] + size["y"] / 2, z=ctr["z"])]
    return None, []


def _settle(c, oids, steps=80):
    """Eklenen nesneler yerlesene (hareket etmeyene) kadar fizigi ilerlet."""
    last, res = None, None
    for _ in range(steps):
        res = c.step(action="AdvancePhysicsStep", timeStep=0.02, allowAutoSimulation=True,
                     renderImage=False)
        pos = {o["objectId"]: (o["position"]["x"], o["position"]["y"], o["position"]["z"])
               for o in res.metadata["objects"] if o["objectId"] in oids}
        if last and pos.keys() == last.keys() and all(
                all(abs(a - b) < 1e-3 for a, b in zip(pos[k], last[k])) for k in pos):
            break
        last = pos
    return res


def ensure_kit(c, ev, rng, kit=None):
    """Eksik nesneleri tezgaha ekler (kit: tip -> en az adet; varsayilan KIT).
    -> (ev, {"added": [...], "failed": [...], "missing_structural": [...]})
    missing_structural: evden gelmesi gereken ama sahnede olmayan tipler (Fridge, CounterTop)."""
    kit = KIT if kit is None else kit
    report = {"added": [], "failed": [], "missing_structural": missing_types(ev, STRUCTURAL)}
    _, pts = surface_points(c, ev)
    rng.shuffle(pts)
    new_ids = set()
    n = 0
    for t, want in kit.items():
        for _ in range(max(0, want - len(objects_of(ev, t)))):
            if not pts:
                report["failed"].append(f"{t}: yerlestirme noktasi kalmadi")
                break
            try:
                asset = pick_asset(t, rng)
            except KeyError as e:
                report["failed"].append(str(e))
                break
            p = pts.pop()
            n += 1
            oid = f"{t}|kit|{n}"
            res = c.step(action="SpawnAsset", assetId=asset["assetId"], generatedId=oid,
                         position=dict(x=p["x"], y=p["y"] + SPAWN_LIFT, z=p["z"]),
                         rotation=dict(x=0, y=rng.random() * 360, z=0), renderImage=False)
            if res.metadata["lastActionSuccess"]:
                new_ids.add(oid)
                report["added"].append(t)
            else:
                report["failed"].append(f"{t}: {res.metadata.get('errorMessage')}")
    if new_ids:
        ev = _settle(c, new_ids) or ev
    return ev, report


def load_ithor(c, floorplan=1):
    """iTHOR mutfagi (FloorPlan1..30): Stove(StoveBurner/StoveKnob), Cabinet, Drawer, Microwave, Fridge...
    ProcTHOR'da olmayan ocak (K3) icin. Ajan sahne tarafindan yerlestirilir."""
    return c.reset(scene=f"FloorPlan{int(floorplan)}")
