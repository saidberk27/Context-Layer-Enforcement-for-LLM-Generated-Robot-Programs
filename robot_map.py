"""Robotun kendi algisi ve hafizasi: odometri, doluluk haritasi, nesne hafizasi, yol planlama.

Robot simulasyon hakkinda HICBIR sey bilmez; yalnizca kendi sensorlerinden ogrenir:
    odometri          baslangic noktasina gore (x, y, yon)  - tekerlek enkoderi gibi
    derinlik kamerasi engel / bos zemin  ->  doluluk izgarasi (harita)
    nesne algilayici  gorunen nesnenin etiketi + goruntu konumu + mesafesi  ->  nesne hafizasi
    tutucu            elinde ne var
Simulasyon metadata'sindan nesne listesi, duvar, oda olcusu gibi hicbir sey buradan okunmaz
(algilayici koprusu sim_sensors.py'dedir; bu modul simulatordan bagimsizdir).

Koordinat sistemi (robotun kendi haritasi, metre):
    baslangic = (0, 0);  +y = baslangictaki bakis yonu;  +x = baslangictaki sag
    yon (th, derece): 0 = +y, pozitif = saga (saat yonu)
"""
import heapq
import math
import time

import numpy as np

CELL = 0.10                 # m; izgara hucre boyutu
GRID_N = 240                # 24 m x 24 m; baslangic ortada
ORG = GRID_N // 2
PLAN_F = 2                  # planlama hucresi = 2x2 ince hucre (0.2 m)
MAX_RANGE = 6.0             # m; derinlik sensorunun kullanilan menzili

# Robot govdesinin ozellikleri (kendi bedenini bilir)
CAM_HEIGHT = 1.58           # m; kamera zeminden yuksekligi
CAM_FOV = 90.0              # derece (ai2thor varsayilani)
CAM_FOV_VERTICAL = True     # True: FOV dikey (Unity). Harita yamuk cikarsa False dene.
BODY_R = 0.17               # m; robotun altindaki hucreler kesin bostur

FLOOR_H = 0.12              # m; bundan alcak noktalar zemin
OBST_MIN_H, OBST_MAX_H = 0.20, 1.60   # m; bu arada kalan noktalar engel
FREE_DEC, OCC_INC, LO_CLIP = 0.6, 1.0, 4.0
OCC_T, FREE_T = 0.4, -0.4   # log-odds esikleri
NEAR_BLIND = 0.6            # m; bu mesafeden yakin bilinmeyen hucreler engel sayilmaz
MERGE_DIST = 0.8            # m; ayni etiketli nesneler bu mesafede birlestirilir


def wrap(a):
    """Aciyi (-180, 180] araligina getir."""
    return (a + 180.0) % 360.0 - 180.0


def set_fov(deg):
    """Kamera gorus acisini ayarla (simulasyondaki ajan kamerasiyla ayni olmali)."""
    global CAM_FOV
    CAM_FOV = float(deg)


def intrinsics(w, h):
    """Kamera odak uzakligi (piksel)."""
    t = math.tan(math.radians(CAM_FOV) / 2.0)
    f = (h if CAM_FOV_VERTICAL else w) / 2.0 / t
    return f, f


def cell(x, y):
    return int(math.floor(x / CELL + 0.5)) + ORG, int(math.floor(y / CELL + 0.5)) + ORG


def _in(i, j):
    return 0 <= i < GRID_N and 0 <= j < GRID_N


def _norm(s):
    return str(s).lower().replace(" ", "").replace("_", "").replace("-", "")


def name_match(label, name):
    """'Table' -> CoffeeTable, SideTable...; buyuk/kucuk harf onemsiz."""
    a, b = _norm(label), _norm(name)
    return bool(b) and (a == b or b in a)


def _dilate(a):
    out = a.copy()
    out[1:, :] |= a[:-1, :]
    out[:-1, :] |= a[1:, :]
    out[:, 1:] |= a[:, :-1]
    out[:, :-1] |= a[:, 1:]
    out[1:, 1:] |= a[:-1, :-1]
    out[:-1, :-1] |= a[1:, 1:]
    out[1:, :-1] |= a[:-1, 1:]
    out[:-1, 1:] |= a[1:, :-1]
    return out


_N8 = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
       (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]


def _search(occ, unk, start, goal=None, goals=None, allow_unknown=True, limit=40000):
    """A* (tek hedef) / Dijkstra (hedef kumesi). Hucre listesi dondurur ya da None."""
    n = occ.shape[0]

    def ok(i, j):
        return 0 <= i < n and 0 <= j < n and not occ[i, j] and (allow_unknown or not unk[i, j])

    def h(i, j):
        if goal is None:
            return 0.0
        dx, dy = abs(i - goal[0]), abs(j - goal[1])
        return (dx + dy) - 0.586 * min(dx, dy)

    g = {start: 0.0}
    came = {}
    heap = [(h(*start), 0.0, start)]
    count = 0
    while heap:
        _, gc, cur = heapq.heappop(heap)
        if gc > g.get(cur, 1e18):
            continue
        if cur == goal or (goals is not None and cur in goals):
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        count += 1
        if count > limit:
            return None
        ci, cj = cur
        for di, dj, cost in _N8:
            ni, nj = ci + di, cj + dj
            if not ok(ni, nj):
                continue
            if di and dj and not (ok(ci + di, cj) and ok(ci, cj + dj)):
                continue
            ng = gc + cost * (1.5 if unk[ni, nj] else 1.0)
            if ng < g.get((ni, nj), 1e18):
                g[(ni, nj)] = ng
                came[(ni, nj)] = cur
                heapq.heappush(heap, (ng + h(ni, nj), ng, (ni, nj)))
    return None


def _snap(occ, g, rad):
    """g engelliyse en yakin bos planlama hucresi (rad hucre icinde)."""
    n = occ.shape[0]
    for r in range(rad + 1):
        best = None
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                if max(abs(di), abs(dj)) != r:
                    continue
                i, j = g[0] + di, g[1] + dj
                if 0 <= i < n and 0 <= j < n and not occ[i, j]:
                    d = di * di + dj * dj
                    if best is None or d < best[0]:
                        best = (d, (i, j))
        if best:
            return best[1]
    return None


def _los(occ, a, b):
    """a'dan b'ye dogru cizgide engel yok mu (planlama hucreleri)."""
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2) + 1
    for k in range(1, n):
        t = k / n
        i = int(round(a[0] + (b[0] - a[0]) * t))
        j = int(round(a[1] + (b[1] - a[1]) * t))
        if occ[i, j]:
            return False
    return True


class Robot:
    """Robotun durumu: poz, harita, nesne hafizasi. Simulasyondan bagimsizdir."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.origin = None          # (x0, z0, yaw0): ilk odometri okumasi = harita orijini
        self.x = self.y = self.th = self.pitch = 0.0
        self.held = ""              # elindeki nesnenin etiketi ("" = bos)
        self.lo = np.zeros((GRID_N, GRID_N), np.float32)        # log-odds (0 = bilinmiyor)
        self.bump = np.zeros((GRID_N, GRID_N), bool)            # carpinca ogrenilen engeller
        n = GRID_N // PLAN_F
        self.banned = np.zeros((n, n), bool)                    # kesfi denenmis sinirlar
        self.landmarks = {}         # etiket -> [{x, y, h, t, n}]
        self.visible = []           # son algidaki nesneler
        self.crosshair = None       # (etiket, mesafe): nisangahtaki nesne
        self.trail = []
        self.n_sense = 0

    # ------------------------------------------------------------------ odometri
    def update_pose(self, pos, yaw, pitch):
        """pos: ajanin dunya konumu {x, z} (odometri); yaw/pitch: robotun kendi bildigi bakis."""
        if self.origin is None:
            self.origin = (pos["x"], pos["z"], yaw)
        x0, z0, yaw0 = self.origin
        dx, dz = pos["x"] - x0, pos["z"] - z0
        r = math.radians(yaw0)
        self.x = dx * math.cos(r) - dz * math.sin(r)
        self.y = dx * math.sin(r) + dz * math.cos(r)
        self.th = wrap(yaw - yaw0)
        self.pitch = pitch
        if not self.trail or math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) > 0.15:
            self.trail.append((self.x, self.y))
            if len(self.trail) > 3000:
                del self.trail[:1000]

    def rel(self, x, y):
        """Harita noktasi -> (mesafe, robotun baktigi yone gore aci; + = sag)."""
        return (math.hypot(x - self.x, y - self.y),
                wrap(math.degrees(math.atan2(x - self.x, y - self.y)) - self.th))

    # ------------------------------------------------------------------ algi
    def sense(self, depth, dets):
        """Derinlik goruntusu (metre, HxW) + nesne algilari -> harita ve hafiza guncelle."""
        self._footprint()
        self.visible, self.crosshair = [], None
        if depth is None:
            return
        h, w = depth.shape[:2]
        self._integrate_depth(depth)
        self._integrate_dets(dets or [], w, h)
        self.n_sense += 1

    def _points(self, z, u, v, w, h):
        """Piksel (u, v) + derinlik z -> (ileri, sag, zeminden yukseklik)."""
        f, _ = intrinsics(w, h)
        xc = (u - w / 2.0) / f * z
        yc = (v - h / 2.0) / f * z
        p = math.radians(self.pitch)
        sp, cp = math.sin(p), math.cos(p)
        return z * cp - yc * sp, xc, CAM_HEIGHT - z * sp - yc * cp

    def _footprint(self):
        ci, cj = cell(self.x, self.y)
        r = 2
        i0, i1 = max(0, ci - r), min(GRID_N, ci + r + 1)
        j0, j1 = max(0, cj - r), min(GRID_N, cj + r + 1)
        ii, jj = np.ogrid[i0:i1, j0:j1]
        m = (ii - ci) ** 2 + (jj - cj) ** 2 <= 3
        sub = self.lo[i0:i1, j0:j1]
        sub[m] = np.minimum(sub[m], -1.0)
        self.bump[i0:i1, j0:j1][m] = False

    def _integrate_depth(self, depth):
        h, w = depth.shape[:2]
        vs = np.arange(3, h, 6)
        us = np.arange(3, w, 6)
        z = np.asarray(depth, np.float32)[np.ix_(vs, us)]
        U, V = np.meshgrid(us.astype(np.float32), vs.astype(np.float32))
        F, R, H = self._points(z, U, V, w, h)
        rng = np.hypot(F, R)
        valid = np.isfinite(z) & (z > 0.15) & (z < MAX_RANGE) & (F > 0.05)
        obst = valid & (H >= OBST_MIN_H) & (H <= OBST_MAX_H)
        floor = valid & (H < FLOOR_H)

        has_o, has_f = obst.any(axis=0), floor.any(axis=0)
        jo = np.where(obst, rng, np.float32(1e9)).argmin(axis=0)     # sutunun en yakin engeli
        jf = np.where(floor, rng, np.float32(-1.0)).argmax(axis=0)   # sutunun en uzak zemini
        use_f = ~has_o & has_f
        sel = has_o | use_f
        if not sel.any():
            return
        cols = np.arange(len(us))
        j = np.where(has_o, jo, jf)
        self._cast(F[j, cols][sel], R[j, cols][sel], has_o[sel])

    def _cast(self, F, R, hit):
        """Her isin icin: robottan hedefe kadar bos, hit ise hedef hucre dolu."""
        th = math.radians(self.th)
        s, c = math.sin(th), math.cos(th)
        dx = F * s + R * c
        dy = F * c - R * s
        L = np.hypot(dx, dy)
        keep = L > 0.05
        dx, dy, L, hit = dx[keep], dy[keep], L[keep], hit[keep]
        if L.size == 0:
            return
        t = np.arange(0.0, MAX_RANGE + 0.1, 0.05, dtype=np.float32)
        k = t[None, :] / L[:, None]
        lim = np.where(hit, L - 0.6 * CELL, L)[:, None]
        px = self.x + k * dx[:, None]
        py = self.y + k * dy[:, None]
        I = np.floor(px / CELL + 0.5).astype(np.int32) + ORG
        J = np.floor(py / CELL + 0.5).astype(np.int32) + ORG
        ok = (t[None, :] <= lim) & (I >= 0) & (I < GRID_N) & (J >= 0) & (J < GRID_N)
        free_hit = np.zeros(self.lo.shape, bool)
        free_hit[I[ok], J[ok]] = True

        occ_hit = np.zeros(self.lo.shape, bool)
        ex = np.floor((self.x + dx[hit]) / CELL + 0.5).astype(np.int32) + ORG
        ey = np.floor((self.y + dy[hit]) / CELL + 0.5).astype(np.int32) + ORG
        eok = (ex >= 0) & (ex < GRID_N) & (ey >= 0) & (ey < GRID_N)
        occ_hit[ex[eok], ey[eok]] = True

        self.lo[free_hit & ~occ_hit] -= FREE_DEC
        self.lo[occ_hit] += OCC_INC
        np.clip(self.lo, -LO_CLIP, LO_CLIP, out=self.lo)

    def _integrate_dets(self, dets, w, h):
        th = math.radians(self.th)
        s, c = math.sin(th), math.cos(th)
        now = time.time()
        for d in dets:
            F, R, H = self._points(d["z"], d["u"], d["v"], w, h)
            rng = math.hypot(F, R)
            wx = self.x + F * s + R * c
            wy = self.y + F * c - R * s
            f, _ = intrinsics(w, h)
            self.visible.append(dict(label=d["label"], rng=rng, h=H, x=wx, y=wy,
                                     bearing=math.degrees(math.atan2(R, F)),
                                     # goruntu merkezine gore dikey aci (+ = asagida): nisan icin egim duzeltmesi
                                     elev=math.degrees(math.atan2(d["v"] - h / 2.0, f))))
            if d.get("center") and (self.crosshair is None or rng < self.crosshair[1]):
                self.crosshair = (d["label"], rng)
            lst = self.landmarks.setdefault(d["label"], [])
            for lm in lst:
                if math.hypot(lm["x"] - wx, lm["y"] - wy) < MERGE_DIST:
                    a = 0.35
                    lm["x"] += a * (wx - lm["x"])
                    lm["y"] += a * (wy - lm["y"])
                    lm["h"] += a * (H - lm["h"])
                    lm["t"], lm["n"] = now, lm["n"] + 1
                    break
            else:
                lst.append(dict(x=wx, y=wy, h=H, t=now, n=1))

    def mark_blocked(self, rel_deg=0.0, dist=0.30):
        """Hareket engellendi: o yondeki hucreyi (kalici) engel isaretle."""
        a = math.radians(self.th + rel_deg)
        i, j = cell(self.x + math.sin(a) * dist, self.y + math.cos(a) * dist)
        if _in(i, j):
            self.bump[i, j] = True

    # ------------------------------------------------------------------ nesne hafizasi
    def labels_for(self, name):
        n = _norm(name)
        exact = [l for l in self.landmarks if _norm(l) == n]
        return exact or [l for l in self.landmarks if n and n in _norm(l)]

    def nearest_landmark(self, name):
        """-> (etiket, {x, y, h, ...}) en yakin hafizadaki nesne ya da None."""
        best = None
        for label in self.labels_for(name):
            for lm in self.landmarks[label]:
                d = math.hypot(lm["x"] - self.x, lm["y"] - self.y)
                if best is None or d < best[0]:
                    best = (d, label, lm)
        return (best[1], best[2]) if best else None

    def visible_match(self, name):
        """Su an gorulenler arasinda name'e uyan (yone en yakin) kayit ya da None."""
        cands = [v for v in self.visible if name_match(v["label"], name)]
        return min(cands, key=lambda v: abs(v["bearing"])) if cands else None

    def forget(self, name):
        hit = self.nearest_landmark(name)
        if hit:
            label, lm = hit
            self.landmarks[label].remove(lm)
            if not self.landmarks[label]:
                del self.landmarks[label]

    # ------------------------------------------------------------------ harita sorgulari
    def occupied(self):
        return (self.lo > OCC_T) | self.bump

    def clearance(self, rel_deg=0.0, max_d=8.0):
        """Verilen yonde (robotun baktigi yone gore, + = sag) en yakin engele ya da
        bilinmeyen alana kadar mesafe. Yakin (NEAR_BLIND) bilinmeyen hucreler engel sayilmaz."""
        a = math.radians(self.th + rel_deg)
        s, c = math.sin(a), math.cos(a)
        d = 0.0
        while d < max_d:
            d += 0.05
            i, j = cell(self.x + s * d, self.y + c * d)
            if not _in(i, j):
                return d
            if self.bump[i, j] or self.lo[i, j] > OCC_T:
                return d
            if d > NEAR_BLIND and self.lo[i, j] >= FREE_T:
                return d
        return max_d

    def most_open_direction(self):
        """En uzaga bos gorunen yon (robotun baktigi yone gore derece, + = sag)."""
        best, ba = -1.0, 0
        for a in sorted(range(-180, 180, 10), key=abs):
            d = self.clearance(a, 10.0)
            if d > best + 1e-6:
                best, ba = d, a
        return ba

    # ------------------------------------------------------------------ planlama
    @staticmethod
    def _pcell(x, y):
        i, j = cell(x, y)
        return i // PLAN_F, j // PLAN_F

    @staticmethod
    def _pxy(pc):
        return ((pc[0] * PLAN_F + (PLAN_F - 1) / 2.0 - ORG) * CELL,
                (pc[1] * PLAN_F + (PLAN_F - 1) / 2.0 - ORG) * CELL)

    def _plan_masks(self):
        n = GRID_N // PLAN_F
        occ_f = self.occupied()
        known = occ_f | (self.lo < FREE_T)
        occ_p = occ_f.reshape(n, PLAN_F, n, PLAN_F).any(axis=(1, 3))
        unk_cnt = (~known).reshape(n, PLAN_F, n, PLAN_F).sum(axis=(1, 3))
        unk = (unk_cnt >= 3) & ~occ_p
        return _dilate(occ_p), unk

    def _prep(self):
        occ, unk = self._plan_masks()
        s = self._pcell(self.x, self.y)
        occ[max(0, s[0] - 1):s[0] + 2, max(0, s[1] - 1):s[1] + 2] = False
        return occ, unk, s

    def plan_step(self, gx, gy, lookahead=1.0):
        """(gx, gy)'ye giden yolun bir sonraki ara noktasi (x, y); yol yoksa None.
        Bilinmeyen alanlar gecilebilir sayilir (daha pahali): giderken kesfedilir."""
        occ, unk, s = self._prep()
        g0 = self._pcell(gx, gy)
        g = _snap(occ, g0, 4)
        if g is None:
            return None
        path = _search(occ, unk, s, goal=g)
        if not path:
            return None
        if len(path) == 1:
            return (gx, gy) if g == g0 else self._pxy(g)
        wp = path[1]
        for c in path[2:]:
            x, y = self._pxy(c)
            if math.hypot(x - self.x, y - self.y) > lookahead or not _los(occ, s, c):
                break
            wp = c
        if wp == g and g == g0:
            return (gx, gy)
        return self._pxy(wp)

    def next_frontier(self):
        """Bilinen bos alanla bilinmeyenin sinirindaki en yakin ulasilabilir nokta (x, y) ya da None."""
        occ, unk, s = self._prep()
        nb = np.zeros_like(unk)
        nb[1:, :] |= unk[:-1, :]
        nb[:-1, :] |= unk[1:, :]
        nb[:, 1:] |= unk[:, :-1]
        nb[:, :-1] |= unk[:, 1:]
        fr = nb & ~unk & ~occ & ~self.banned
        if not fr.any():
            return None
        goals = set(zip(*(a.tolist() for a in np.nonzero(fr))))
        path = _search(occ, unk, s, goals=goals, allow_unknown=False)
        return self._pxy(path[-1]) if path else None

    def ban_frontier(self, x, y, rad=1):
        pi, pj = self._pcell(x, y)
        self.banned[max(0, pi - rad):pi + rad + 1, max(0, pj - rad):pj + rad + 1] = True

    # ------------------------------------------------------------------ gosterim
    def bbox(self):
        """Bilinen alanin (+ robotun) ince hucre sinirlari (i0, i1, j0, j1)."""
        known = self.occupied() | (self.lo < FREE_T)
        ci, cj = cell(self.x, self.y)
        ii, jj = np.nonzero(known)
        if ii.size:
            i0, i1 = min(int(ii.min()), ci), max(int(ii.max()), ci)
            j0, j1 = min(int(jj.min()), cj), max(int(jj.max()), cj)
        else:
            i0 = i1 = ci
            j0 = j1 = cj
        pad = 3
        return (max(0, i0 - pad), min(GRID_N - 1, i1 + pad),
                max(0, j0 - pad), min(GRID_N - 1, j1 + pad))

    def known_any(self):
        return bool((self.occupied() | (self.lo < FREE_T)).any())

    def ascii_map(self, max_w=64, max_h=36):
        """LLM icin metin haritasi. -> (metin, karakter_olcegi_m, bilgi sozlugu)
        '#' engel, '.' bos, ' ' bilinmiyor, A-Z nesneler, ^>v< robot (yonuyle)."""
        i0, i1, j0, j1 = self.bbox()
        w, h = i1 - i0 + 1, j1 - j0 + 1
        f = 2
        while (w + f - 1) // f > max_w or (h + f - 1) // f > max_h:
            f += 1
        nx, ny = (w + f - 1) // f, (h + f - 1) // f
        occ = self.occupied()[i0:i1 + 1, j0:j1 + 1]
        fre = (self.lo < FREE_T)[i0:i1 + 1, j0:j1 + 1]
        grid = [[" "] * nx for _ in range(ny)]
        for by in range(ny):
            for bx in range(nx):
                sl = (slice(bx * f, (bx + 1) * f), slice(by * f, (by + 1) * f))
                if occ[sl].any():
                    grid[by][bx] = "#"
                elif fre[sl].any():
                    grid[by][bx] = "."
        legend = {}
        for idx, label in enumerate(sorted(self.landmarks)[:26]):
            letter = chr(ord("A") + idx)
            legend[letter] = label
            for lm in self.landmarks[label]:
                ci, cj = cell(lm["x"], lm["y"])
                bx, by = (ci - i0) // f, (cj - j0) // f
                if 0 <= bx < nx and 0 <= by < ny:
                    grid[by][bx] = letter
        ci, cj = cell(self.x, self.y)
        bx, by = (ci - i0) // f, (cj - j0) // f
        if 0 <= bx < nx and 0 <= by < ny:
            t = self.th
            grid[by][bx] = "^" if -45 <= t < 45 else ">" if 45 <= t < 135 else \
                "<" if -135 <= t < -45 else "v"
        text = "\n".join("".join(grid[by]) for by in range(ny - 1, -1, -1))
        info = dict(x0=(i0 - ORG - 0.5) * CELL, y1=(j1 - ORG + 0.5) * CELL, legend=legend,
                    empty=not self.known_any(), nx=nx, ny=ny)
        info["x1"] = info["x0"] + nx * f * CELL
        info["y0"] = info["y1"] - ny * f * CELL
        return text, f * CELL, info

    def render_rgb(self):
        """Mini harita goruntusu: (rgb[x, y_yukaridan_asagi, 3], (i0, i1, j0, j1))."""
        i0, i1, j0, j1 = self.bbox()
        occ = self.occupied()[i0:i1 + 1, j0:j1 + 1]
        fre = (self.lo < FREE_T)[i0:i1 + 1, j0:j1 + 1] & ~occ
        rgb = np.empty(occ.shape + (3,), np.uint8)
        rgb[:] = (20, 20, 34)
        rgb[fre] = (70, 82, 112)
        rgb[occ] = (235, 235, 245)
        rgb[self.bump[i0:i1 + 1, j0:j1 + 1]] = (255, 110, 110)
        return rgb[:, ::-1], (i0, i1, j0, j1)
