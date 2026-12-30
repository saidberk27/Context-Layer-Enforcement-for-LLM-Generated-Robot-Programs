"""Simulasyon -> robot algi koprusu: simule edilmis NESNE ALGILAYICI.

Gercek robotta bunun yerini egitilmis bir nesne tespit modeli alir. Burada ai2thor'un nesne kutulari
kameraya izdusurulur, derinlik goruntusuyle gorunurluk (kapanma) dogrulanir ve robota yalnizca
sunlar verilir:  etiket + goruntudeki konum (piksel) + olculen derinlik.
Robot dunya koordinati, nesne kimligi ya da gorunmeyen nesneler hakkinda hicbir sey ogrenmez;
konumu kendi poziyle ve derinlikten kendisi hesaplar (robot_map.Robot._integrate_dets).
"""
import math

import numpy as np

from robot_map import intrinsics

STRUCT = ("wall", "floor", "ceiling", "room", "doorway", "doorframe")
MAX_DET_RANGE = 8.0     # m
HIT_TOL = 0.25          # m; derinlik, nesnenin derinlik araligina bu kadar uyarsa "nesneyi goruyor"
MIN_HITS = 2            # 5x5 ornekten en az bu kadari tutmali


def _enclosed(o, byid):
    """Nesne kapali (acilabilir ve kapali) bir kabin icinde mi? Derinlik kapagi gorur, icini degil;
    kutu kapaga cok yakin oldugundan derinlik testi tek basina bunu ayiramiyordu."""
    for pid in o.get("parentReceptacles") or []:
        par = byid.get(pid)
        if par and par.get("openable") and not par.get("isOpen"):
            return True
    return False


def detect_objects(meta, depth, yaw, pitch):
    """meta: ai2thor metadata, depth: (H, W) metre, yaw/pitch: kamera bakisi (derece).
    -> [{label, u, v, z, frac, center}]  (center: nisangah bu nesnenin uzerinde mi)"""
    if depth is None:
        return []
    h, w = depth.shape[:2]
    f, _ = intrinsics(w, h)
    ag = (meta.get("agent") or {}).get("position") or {}
    cam = meta.get("cameraPosition") or {}
    cx = cam.get("x", ag.get("x", 0.0))
    cy = cam.get("y", ag.get("y", 0.0) + 0.675)
    cz = cam.get("z", ag.get("z", 0.0))
    ry, rp = math.radians(yaw), math.radians(pitch)
    sy, cyw = math.sin(ry), math.cos(ry)
    sp, cp = math.sin(rp), math.cos(rp)
    corner = np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)])
    cdepth = float(depth[h // 2, w // 2])

    objs = meta.get("objects", [])
    byid = {o.get("objectId"): o for o in objs}
    out = []
    for o in objs:
        label = o.get("objectType") or ""
        if not label or label.lower().startswith(STRUCT) or o.get("isPickedUp"):
            continue
        if _enclosed(o, byid):          # kapali dolap / buzdolabi / mikrodalga icindeki nesne gorunmez
            continue
        box = o.get("axisAlignedBoundingBox") or {}
        c, s = box.get("center"), box.get("size")
        if not c or not s:
            continue
        P = np.array([c["x"] - cx, c["y"] - cy, c["z"] - cz]) + corner * np.array(
            [s["x"], s["y"], s["z"]])
        F = P[:, 0] * sy + P[:, 2] * cyw          # ileri
        R = P[:, 0] * cyw - P[:, 2] * sy          # sag
        U = P[:, 1]                               # yukari
        zc = F * cp - U * sp                      # optik eksen boyunca derinlik
        yc = -F * sp - U * cp                     # asagi
        front = zc > 0.2
        if not front.any():
            continue
        zf = zc[front]
        u = w / 2.0 + f * R[front] / zf
        v = h / 2.0 + f * yc[front] / zf
        x0, x1 = int(max(0, math.floor(u.min()))), int(min(w - 1, math.ceil(u.max())))
        y0, y1 = int(max(0, math.floor(v.min()))), int(min(h - 1, math.ceil(v.max())))
        if x1 < x0 or y1 < y0:
            continue
        zmin, zmax = float(zf.min()), float(zf.max())
        if zmin > MAX_DET_RANGE:
            continue
        us = np.linspace(x0, x1, 5).astype(int)      # 5x5 ornek: kucuk nesneler (kumanda) kacmasin
        vs = np.linspace(y0, y1, 5).astype(int)
        d = np.asarray(depth, np.float32)[np.ix_(vs, us)]
        hit = np.isfinite(d) & (d >= zmin - HIT_TOL) & (d <= zmax + HIT_TOL)
        if hit.sum() < MIN_HITS:
            continue
        UU, VV = np.meshgrid(us, vs)
        z = float(np.median(d[hit]))
        if z > MAX_DET_RANGE:
            continue
        on_center = (x0 <= w // 2 <= x1 and y0 <= h // 2 <= y1
                     and zmin - HIT_TOL <= cdepth <= zmax + HIT_TOL)
        out.append(dict(label=label, u=float(UU[hit].mean()), v=float(VV[hit].mean()), z=z,
                        frac=float(hit.mean()), center=bool(on_center)))
    return out
