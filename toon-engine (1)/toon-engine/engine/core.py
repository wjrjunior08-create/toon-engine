"""toon core: 3D camera, procedural textures, textured+lit quads, boxes, light patches, post FX."""
import numpy as np, cv2, math
from functools import lru_cache
W, H = 1080, 1920
AA = cv2.LINE_AA
OUTLINE = (28, 38, 62)      # dark warm brown (BGR)

def hx(h):
    h = h.lstrip('#'); return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))
def back_out(k, s=1.70158):
    k = clamp(k) - 1; return k * k * ((s + 1) * k + s) + 1
def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def ease(t): t = clamp(t); return t * t * (3 - 2 * t)
def seg(t, a, b): return clamp((t - a) / max(1e-6, b - a))
def lerp(a, b, t): return a + (b - a) * t
def mixc(a, b, t): return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))

# ------------------------------------------------------------------ camera
class Cam:
    def __init__(s, pos, yaw=0.0, pitch=0.0, roll=0.0, f=1100.0, target=None):
        s.pos = np.array(pos, float); s.f = f; s.roll = roll
        if target is not None:
            d = np.array(target, float) - s.pos
            yaw = math.atan2(d[0], d[2]); pitch = math.atan2(d[1], math.hypot(d[0], d[2]))
        s.yaw, s.pitch = yaw, pitch
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        s.fw = np.array([sy * cp, sp, cy * cp]); s.rt = np.array([cy, 0, -sy]); s.up = np.cross(s.fw, s.rt)
    def cam_space(s, P):
        v = np.asarray(P, float) - s.pos
        return v @ s.rt, v @ s.up, v @ s.fw
    def proj(s, P):
        x, y, z = s.cam_space(P)
        if s.roll:
            c, sn = math.cos(s.roll), math.sin(s.roll); x, y = x * c - y * sn, x * sn + y * c
        zz = np.maximum(z, 1e-3)
        return W / 2 + s.f * x / zz, H / 2 - s.f * y / zz, z

# ------------------------------------------------------------------ textures
def _noise(h, w, cells, seed, octaves=3):
    r = np.random.RandomState(seed); out = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(octaves):
        c = max(2, int(cells * (2 ** o)))
        n = r.rand(c, max(2, int(c * w / h))).astype(np.float32)
        out += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp; tot += amp; amp *= 0.5
    return out / tot

def _col(c): return np.array(c, np.float32)[None, None]

@lru_cache(maxsize=64)
def tex_bricks(base, w=1024, h=1024, rows=14, cols=7, mortar=None, var=0.10, seed=1):
    r = np.random.RandomState(seed); t = np.zeros((h, w, 3), np.float32); t[:] = _col(base)
    bh = h / rows; bw = w / cols
    mortar = mortar or tuple(int(v * 0.55) for v in base)
    t[:] = _col(mortar)
    for j in range(rows):
        off = (bw / 2) if j % 2 else 0
        for i in range(-1, cols + 1):
            x0 = int(i * bw + off); y0 = int(j * bh)
            k = 1 + r.uniform(-var, var)
            col = np.clip(np.array(base, np.float32) * k, 0, 255)
            cv2.rectangle(t, (x0 + 3, y0 + 3), (int(x0 + bw - 3), int(y0 + bh - 3)), tuple(float(v) for v in col), -1)
            cv2.rectangle(t, (x0 + 3, y0 + 3), (int(x0 + bw - 3), y0 + 7), tuple(float(min(255, v * 1.12)) for v in col), -1)
    t *= (0.92 + 0.16 * _noise(h, w, 6, seed + 5))[..., None]
    return np.clip(t, 0, 255).astype(np.uint8)

@lru_cache(maxsize=64)
def tex_planks(base, w=1024, h=1024, rows=8, seed=2, vertical=False):
    r = np.random.RandomState(seed); t = np.zeros((h, w, 3), np.float32)
    for j in range(rows):
        k = 1 + r.uniform(-0.12, 0.12); y0 = int(j * h / rows)
        col = np.clip(np.array(base, np.float32) * k, 0, 255)
        t[y0:int((j + 1) * h / rows)] = col
        t[y0:y0 + 4] = col * 0.5
        for g in range(6):
            yy = y0 + r.randint(8, int(h / rows) - 8)
            xs = np.arange(0, w, 8); ys = yy + 4 * np.sin(xs / 90.0 + r.rand() * 6)
            cv2.polylines(t, [np.stack([xs, ys], 1).astype(np.int32)], False, tuple(float(v) for v in col * 0.82), 2, AA)
    t *= (0.9 + 0.2 * _noise(h, w, 4, seed + 3))[..., None]
    t = np.clip(t, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(t.transpose(1, 0, 2)) if vertical else t

@lru_cache(maxsize=64)
def tex_plain(base, w=512, h=512, var=0.07, seed=3, cells=4, grain=0.02):
    t = np.zeros((h, w, 3), np.float32); t[:] = _col(base)
    t *= (1 - var + 2 * var * _noise(h, w, cells, seed))[..., None]
    t *= (1 + grain * np.random.RandomState(seed).randn(h, w, 1)).astype(np.float32)
    return np.clip(t, 0, 255).astype(np.uint8)

@lru_cache(maxsize=64)
def tex_carpet(base, w=1024, h=1024, seed=4, grid=True):
    t = tex_plain(base, w, h, 0.10, seed, 8, 0.05).astype(np.float32)
    if grid:
        for k in range(0, w, 128): t[:, k:k + 3] *= 1.18
        for k in range(0, h, 128): t[k:k + 3] *= 1.18
    return np.clip(t, 0, 255).astype(np.uint8)

@lru_cache(maxsize=64)
def tex_checker(c1, c2, n=8, size=1024):
    t = np.zeros((size, size, 3), np.uint8); s = size // n
    for j in range(n):
        for i in range(n): t[j * s:(j + 1) * s, i * s:(i + 1) * s] = c1 if (i + j) % 2 == 0 else c2
    return (t.astype(np.float32) * (0.95 + 0.1 * _noise(size, size, 6, 9))[..., None]).clip(0, 255).astype(np.uint8)

@lru_cache(maxsize=16)
def tex_rings(c1, c2, size=1024, n=9):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32); r = np.hypot(xx - size / 2, yy - size / 2) / (size / 2)
    band = ((r * n).astype(int) % 2).astype(np.float32)[..., None]
    t = _col(c1) * (1 - band) + _col(c2) * band
    t *= (0.94 + 0.12 * _noise(size, size, 8, 5))[..., None]
    return np.clip(t, 0, 255).astype(np.uint8)

@lru_cache(maxsize=16)
def tex_wallpaper(base, dot, size=1024, seed=6):
    t = tex_plain(base, size, size, 0.05, seed).astype(np.float32); r = np.random.RandomState(seed)
    for j in range(0, size, 128):
        for i in range(0, size, 128):
            c = (i + 64 + (64 if (j // 128) % 2 else 0), j + 64)
            cv2.circle(t, c, 9, dot, -1, AA)
    return np.clip(t, 0, 255).astype(np.uint8)

@lru_cache(maxsize=16)
def tex_tufted(base, size=1024):
    t = tex_plain(base, size, size, 0.05, 7).astype(np.float32)
    for j in range(0, size, 100):
        for i in range(0, size, 100):
            cv2.line(t, (i, j), (i + 100, j + 100), tuple(v * 0.55 for v in base), 3, AA)
            cv2.line(t, (i + 100, j), (i, j + 100), tuple(v * 0.55 for v in base), 3, AA)
            cv2.circle(t, (i + 50, j + 50), 5, tuple(min(255, v * 1.3) for v in base), -1, AA)
    return np.clip(t, 0, 255).astype(np.uint8)

# ------------------------------------------------------------------ lights
class Light:
    def __init__(s, pos, col=(1, 1, 1), inten=1.0, rad=4.0, spot=None, cone=(0.6, 0.85)):
        s.pos = np.array(pos, float); s.col = np.array(col, float); s.inten = inten; s.rad = rad
        s.spot = None if spot is None else np.array(spot, float) / np.linalg.norm(spot); s.cone = cone

def lighting(P3, n, lights, amb):
    """P3: (h,w,3) world positions, n: unit normal (3,), returns (h,w,3) BGR multiplier"""
    out = np.zeros(P3.shape, np.float32) + np.array(amb, np.float32)
    for L in lights:
        v = L.pos[None, None] - P3; d2 = (v ** 2).sum(-1); d = np.sqrt(d2) + 1e-6
        ndl = np.clip((v @ n) / d, 0, 1) if n is not None else np.ones_like(d)
        ndl = 0.25 + 0.75 * ndl
        att = 1.0 / (1.0 + d2 / (L.rad ** 2))
        if L.spot is not None:
            cs = (-v / d[..., None]) @ L.spot
            att = att * np.clip((cs - L.cone[0]) / (L.cone[1] - L.cone[0]), 0, 1)
        out += (att * ndl * L.inten)[..., None] * L.col[None, None].astype(np.float32)
    return out

# ------------------------------------------------------------------ rasterization of textured quads
class Frame:
    def __init__(s):
        s.img = np.zeros((H, W, 3), np.uint8); s.z = np.full((H, W), 1e4, np.float32)

def _warp_core(fr, tex, dst, zc, outline=None, olw=3, alpha=1.0):
    dst = np.float32(dst); th, tw = tex.shape[:2]
    x0, y0 = np.floor(dst.min(0)).astype(int) - 2; x1, y1 = np.ceil(dst.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2: return
    edge = 0.5 * (np.linalg.norm(dst[1] - dst[0]) + np.linalg.norm(dst[2] - dst[3]))
    if edge < tw * 0.5 and edge > 1:
        nw = max(8, int(edge * 1.6)); nh = max(8, int(th * nw / tw)); tex = cv2.resize(tex, (nw, nh), interpolation=cv2.INTER_AREA); th, tw = nh, nw
    src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
    M = cv2.getPerspectiveTransform(src, dst - np.float32([x0, y0]))
    has_a = tex.shape[2] == 4
    col = cv2.warpPerspective(np.ascontiguousarray(tex[..., :3]), M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(mask, np.round((dst - np.float32([x0, y0])) * 16).astype(np.int32), 255, AA, 4)
    a = mask.astype(np.float32) / 255
    if has_a:
        a = a * cv2.warpPerspective(np.ascontiguousarray(tex[..., 3]), M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32) / 255
    a *= alpha
    roi = fr.img[y0:y1, x0:x1].astype(np.float32)
    fr.img[y0:y1, x0:x1] = (roi * (1 - a[..., None]) + col.astype(np.float32) * a[..., None]).astype(np.uint8)
    zt = np.zeros((8, 8), np.float32)
    uu, vv = np.meshgrid((np.arange(8) + 0.5) / 8, (np.arange(8) + 0.5) / 8)
    z = zc[0] * (1 - uu) * (1 - vv) + zc[1] * uu * (1 - vv) + zc[2] * uu * vv + zc[3] * (1 - uu) * vv
    M2 = cv2.getPerspectiveTransform(np.float32([[0, 0], [8, 0], [8, 8], [0, 8]]), dst - np.float32([x0, y0]))
    zw = cv2.warpPerspective(z.astype(np.float32), M2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    zr = fr.z[y0:y1, x0:x1]; fr.z[y0:y1, x0:x1] = np.where(a > 0.5, zw, zr)
    if outline is not None:
        cv2.polylines(fr.img, [np.round(dst).astype(np.int32)], True, outline, int(olw), AA)

def quad(fr, cam, P, tex, rep=(1, 1), lights=(), amb=(0.5, 0.5, 0.55), n=None, outline=None, olw=3, alpha=1.0, tint=None, emissive=0.0, gamma=1.0):
    P = np.array(P, float)
    if rep != (1, 1): tex = np.tile(tex, (int(rep[1]), int(rep[0]), 1))
    th, tw = tex.shape[:2]
    if n is None:
        n = np.cross(P[1] - P[0], P[3] - P[0]); n = n / (np.linalg.norm(n) + 1e-9)
        if np.dot(n, cam.pos - P.mean(0)) < 0: n = -n
    gh, gw = 40, 40
    uu, vv = np.meshgrid((np.arange(gw) + 0.5) / gw, (np.arange(gh) + 0.5) / gh)
    P3 = (P[0][None, None] * ((1 - uu) * (1 - vv))[..., None] + P[1][None, None] * (uu * (1 - vv))[..., None] +
          P[2][None, None] * (uu * vv)[..., None] + P[3][None, None] * ((1 - uu) * vv)[..., None])
    lt = lighting(P3.astype(np.float32), n, lights, amb) + emissive
    if tint is not None: lt = lt * np.array(tint, np.float32)
    lt = np.clip(lt, 0, 2.2) ** gamma
    sx, sy, zc = cam.proj(P)
    def render(Pc, tex_c, ltc):
        sxc, syc, zcc = cam.proj(Pc)
        lt_up = cv2.resize(ltc, (tex_c.shape[1], tex_c.shape[0]), interpolation=cv2.INTER_LINEAR)
        lit = tex_c.astype(np.float32)
        lit[..., :3] = np.clip(lit[..., :3] * lt_up, 0, 255)
        _warp_core(fr, lit.astype(np.uint8), np.stack([sxc, syc], 1), zcc, outline, olw, alpha)
    if (zc > 0.35).all():
        render(P, tex, lt); return
    if (zc < 0.35).all(): return
    N = 10
    for j in range(N):
        for i in range(N):
            u0, u1, v0, v1 = i / N, (i + 1) / N, j / N, (j + 1) / N
            def bl(u, v): return P[0] * (1 - u) * (1 - v) + P[1] * u * (1 - v) + P[2] * u * v + P[3] * (1 - u) * v
            Pc = np.array([bl(u0, v0), bl(u1, v0), bl(u1, v1), bl(u0, v1)])
            if (cam.cam_space(Pc)[2] < 0.35).any(): continue
            tc = tex[int(v0 * th):max(int(v0 * th) + 2, int(v1 * th)), int(u0 * tw):max(int(u0 * tw) + 2, int(u1 * tw))]
            lc = lt[int(v0 * gh):max(int(v0 * gh) + 1, int(v1 * gh)), int(u0 * gw):max(int(u0 * gw) + 1, int(u1 * gw))]
            render(Pc, tc, lc)

def box(fr, cam, base, size, tex_side, tex_top=None, yaw=0.0, lights=(), amb=(0.5, 0.5, 0.55), outline=OUTLINE, olw=4, rep_side=(1, 1), tex_front=None):
    """base = center of bottom face; size=(w,h,d)"""
    w, h, d = size; c, s_ = math.cos(yaw), math.sin(yaw)
    def pt(x, y, z): return np.array([base[0] + x * c + z * s_, base[1] + y, base[2] - x * s_ + z * c])
    hx_, hz_ = w / 2, d / 2
    corners = {'fl': (-hx_, -hz_), 'fr': (hx_, -hz_), 'br': (hx_, hz_), 'bl': (-hx_, hz_)}
    faces = [('front', [pt(-hx_, 0, -hz_), pt(hx_, 0, -hz_), pt(hx_, h, -hz_), pt(-hx_, h, -hz_)], (0, 0, -1)),
             ('back', [pt(hx_, 0, hz_), pt(-hx_, 0, hz_), pt(-hx_, h, hz_), pt(hx_, h, hz_)], (0, 0, 1)),
             ('left', [pt(-hx_, 0, hz_), pt(-hx_, 0, -hz_), pt(-hx_, h, -hz_), pt(-hx_, h, hz_)], (-1, 0, 0)),
             ('right', [pt(hx_, 0, -hz_), pt(hx_, 0, hz_), pt(hx_, h, hz_), pt(hx_, h, -hz_)], (1, 0, 0)),
             ('top', [pt(-hx_, h, -hz_), pt(hx_, h, -hz_), pt(hx_, h, hz_), pt(-hx_, h, hz_)], (0, 1, 0))]
    vis = []
    for name, P, nl in faces:
        nw = np.array([nl[0] * c + nl[2] * s_, nl[1], -nl[0] * s_ + nl[2] * c], float)
        ctr = np.mean(P, 0)
        if np.dot(nw, cam.pos - ctr) > 0: vis.append((-cam.cam_space(ctr)[2], name, P, nw))
    vis.sort(key=lambda x: x[0])
    for _, name, P, nw in vis:
        t = tex_top if (name == 'top' and tex_top is not None) else (tex_front if (name == 'front' and tex_front is not None) else tex_side)
        # flip vertical so v=0 is top: our P order starts at bottom; texture row0 should be top -> reorder
        Pq = [P[3], P[2], P[1], P[0]] if name != 'top' else P
        quad(fr, cam, Pq, t, rep_side if name != 'top' else (1, 1), lights, amb, nw, outline, olw)

# ------------------------------------------------------------------ light FX & post
def light_patch(img, cam, P, col, strength=0.4, blur=18, grad=None):
    """additive soft light polygon in world space (window light on wall, shafts). grad=(i0,i1) alpha along P0->P3 axis"""
    sx, sy, z = cam.proj(np.array(P, float))
    pts = np.stack([sx, sy], 1)
    x0, y0 = np.floor(pts.min(0)).astype(int) - int(blur * 3); x1, y1 = np.ceil(pts.max(0)).astype(int) + int(blur * 3)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4: return
    m = np.zeros((y1 - y0, x1 - x0), np.float32)
    cv2.fillConvexPoly(m, np.round((pts - [x0, y0]) * 16).astype(np.int32), 1.0, AA, 4)
    if grad is not None:
        a = pts[0] - [x0, y0]; b = pts[3] - [x0, y0]; ax = b - a; L2 = (ax ** 2).sum() + 1e-6
        yy, xx = np.mgrid[0:y1 - y0, 0:x1 - x0].astype(np.float32)
        tpar = np.clip(((xx - a[0]) * ax[0] + (yy - a[1]) * ax[1]) / L2, 0, 1)
        m *= (grad[0] + (grad[1] - grad[0]) * tpar)
    m = cv2.GaussianBlur(m, (0, 0), blur)
    roi = img[y0:y1, x0:x1].astype(np.float32)
    add = m[..., None] * strength * np.array(col, np.float32)[None, None]
    img[y0:y1, x0:x1] = np.clip(roi + add, 0, 255).astype(np.uint8)

def glow_spot(img, cx, cy, r, col, strength=0.6):
    x0, y0, x1, y1 = int(max(0, cx - r)), int(max(0, cy - r)), int(min(W, cx + r)), int(min(H, cy + r))
    if x1 <= x0 or y1 <= y0: return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    a = np.clip(1 - d, 0, 1) ** 2 * strength
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = np.clip(roi + a[..., None] * np.array(col, np.float32)[None, None], 0, 255).astype(np.uint8)

def dof(fr, focus_z, amount=1.0, max_sigma=9):
    z = np.maximum(fr.z, 0.5)
    coc = np.clip(np.abs(1.0 / z - 1.0 / focus_z) * focus_z * amount, 0, 1)
    sm = cv2.resize(fr.img, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    b1 = cv2.resize(cv2.GaussianBlur(sm, (0, 0), max_sigma * 0.5 / 2 * 1.0 + 0.1), (W, H)); b2 = cv2.resize(cv2.GaussianBlur(sm, (0, 0), max_sigma / 2), (W, H))
    c = coc[..., None]
    img = fr.img.astype(np.float32)
    out = np.where(c < 0.5, img * (1 - c * 2) + b1 * (c * 2), b1 * (2 - c * 2) + b2 * (c * 2 - 1))
    fr.img = out.clip(0, 255).astype(np.uint8)

def bloom(img, thresh=205, sigma=14, k=0.5):
    sm = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    br = np.clip(sm.astype(np.float32) - thresh, 0, 255) * (255.0 / (255 - thresh))
    br = cv2.GaussianBlur(br, (0, 0), sigma / 2)
    return np.clip(img.astype(np.float32) + cv2.resize(br, (W, H), interpolation=cv2.INTER_LINEAR) * k, 0, 255).astype(np.uint8)

_VIG = {}
def vignette(img, k=0.35):
    key = k
    if key not in _VIG:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 1.41
        _VIG[key] = (1 - k * np.clip(d, 0, 1) ** 2.2)[..., None].astype(np.float32)
    return (img.astype(np.float32) * _VIG[key]).astype(np.uint8)

def grade(img, lift=(0, 0, 0), gain=(1, 1, 1), sat=1.05, contrast=1.04):
    f = img.astype(np.float32) / 255
    f = f * np.array(gain, np.float32) + np.array(lift, np.float32)
    g = f.mean(-1, keepdims=True); f = g + (f - g) * sat
    f = (f - 0.5) * contrast + 0.5
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)

def grain(img, k=3.0, seed=0):
    """film grain at half resolution (optional: k<=0 returns img untouched)"""
    if k <= 0: return img
    n = np.random.RandomState(seed).randn(H // 2, W // 2).astype(np.float32) * k
    n = cv2.resize(n, (W, H), interpolation=cv2.INTER_NEAREST)[..., None]
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)

def sky(fr, top, bot, hz=None):
    t = np.linspace(0, 1, H)[:, None, None]
    fr.img[:] = (np.array(top, np.float32) * (1 - t) + np.array(bot, np.float32) * t).repeat(W, 1).astype(np.uint8)
    fr.z[:] = 1e4

# ================================================================== v0.2 additions
# ------------------------------------------------------------------ sprites (PNG creatures / props)
@lru_cache(maxsize=32)
def _load_png(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None: raise FileNotFoundError(path)
    if im.ndim == 2: im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 3: im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
    ys, xs = np.where(im[..., 3] > 8)
    if len(xs): im = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return np.ascontiguousarray(im)

def draw_sprite(fr, cam, pos, png_path, h, flip=False, tint=(1, 1, 1), shadow=True, safe=False, margin=36):
    """Transparent PNG standing at world pos (feet = bottom-centre), h = height in metres."""
    sp = _load_png(png_path)
    if safe: pos, h = safe_pos(cam, pos, h * sp.shape[1] / sp.shape[0], h, margin)
    sx, sy, z = cam.proj(np.array(pos, float))
    if z < 0.4: return
    hp = int(round(h * cam.f / z))
    if hp < 2 or hp > 6000: return
    wp = max(1, int(round(sp.shape[1] * hp / sp.shape[0])))
    sp = cv2.resize(sp, (wp, hp), interpolation=cv2.INTER_AREA if hp < sp.shape[0] else cv2.INTER_LINEAR)
    if flip: sp = sp[:, ::-1]
    if shadow:
        sh = np.zeros((H, W), np.float32)
        cv2.ellipse(sh, (int(sx), int(sy)), (max(2, int(wp * 0.42)), max(2, int(hp * 0.05))), 0, 0, 360, 1.0, -1, AA)
        sh = cv2.GaussianBlur(sh, (0, 0), max(1.0, hp * 0.015))
        fr.img[:] = (fr.img.astype(np.float32) * (1 - 0.45 * sh[..., None])).astype(np.uint8)
    x0 = int(round(sx - wp / 2)); y0 = int(round(sy - hp))
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + wp), min(H, y0 + hp)
    if xb <= xa or yb <= ya: return
    s = sp[ya - y0:yb - y0, xa - x0:xb - x0]; a = s[..., 3:4].astype(np.float32) / 255
    col = np.clip(s[..., :3].astype(np.float32) * np.array(tint, np.float32), 0, 255)
    roi = fr.img[ya:yb, xa:xb].astype(np.float32)
    fr.img[ya:yb, xa:xb] = (roi * (1 - a) + col * a).astype(np.uint8)
    zr = fr.z[ya:yb, xa:xb]; fr.z[ya:yb, xa:xb] = np.where(a[..., 0] > 0.5, z, zr)

# ------------------------------------------------------------------ depth queue + safe bounds
L_SKY, L_GROUND, L_FAR, L_SIDE, L_SCENE, L_FX = 0, 1, 2, 3, 4, 6   # draw layers; inside a layer: far -> near

def safe_pos(cam, pos, w_m, h_m, margin=36):
    """Clamp a standing object (width/height in metres) so its screen footprint stays inside the frame.
    Returns (new_pos, new_h): shifts sideways in the camera plane and shrinks only if the head would leave the top."""
    sx, sy, z = cam.proj(np.array(pos, float))
    if z < 0.4: return np.array(pos, float), h_m
    ppm = cam.f / z; hw = w_m * ppm / 2; hp = h_m * ppm; sc = 1.0
    if sy - hp < margin and sy - margin > 120: sc = max(0.3, (sy - margin) / hp)
    hw *= sc
    nx = clamp(sx, margin + hw, W - margin - hw) if W - 2 * margin > 2 * hw else W / 2
    p = np.array(pos, float) + cam.rt * ((nx - sx) * z / cam.f)
    return p, h_m * sc

class SceneQueue:
    """Collect draw calls and flush by (layer, far->near). Backgrounds go to L_SKY..L_SIDE, props + characters to
    L_SCENE (depth sorted together, so a baker behind a counter works), overlays to L_FX."""
    def __init__(s, fr, cam): s.fr, s.cam, s.items = fr, cam, []
    def add(s, z, fn, layer=L_SCENE): s.items.append((layer, -float(z), len(s.items), fn))
    def _z(s, P): return float(s.cam.cam_space(np.mean(np.array(P, float).reshape(-1, 3), 0))[2])
    def quad(s, P, tex, layer=L_SCENE, **kw): s.add(s._z(P), lambda: quad(s.fr, s.cam, P, tex, **kw), layer)
    def box(s, base, size, tex_side, tex_top=None, layer=L_SCENE, **kw):
        c = (base[0], base[1] + size[1] / 2, base[2]); s.add(s._z(c), lambda: box(s.fr, s.cam, base, size, tex_side, tex_top, **kw), layer)
    def char(s, pos, safe=False, layer=L_SCENE, **kw):
        from char import draw_char
        if safe:
            h = kw.get('h', 1.75); pos, h = safe_pos(s.cam, pos, 0.75 * h / 1.75 + (0.35 if kw.get('aura_col') is not None else 0), h); kw['h'] = h
        s.add(s._z(pos), lambda: draw_char(s.fr, s.cam, pos, **kw), layer)
    def sprite(s, pos, png_path, h, layer=L_SCENE, **kw): s.add(s._z(pos), lambda: draw_sprite(s.fr, s.cam, pos, png_path, h, **kw), layer)
    def custom(s, pos, fn, layer=L_SCENE): s.add(s._z(pos), fn, layer)
    def fx(s, fn): s.add(0, fn, L_FX)
    def flush(s):
        for _, _, _, fn in sorted(s.items, key=lambda it: (it[0], it[1], it[2])): fn()
        s.items = []

def apply_fog(fr, col, near=18.0, far=80.0, strength=0.85):
    """Aerial perspective using the z-buffer (sky untouched). Call after flush()."""
    m = fr.z < 1e3; a = np.clip((fr.z - near) / (far - near), 0, 1) ** 1.2 * strength * m
    fr.img[:] = (fr.img.astype(np.float32) * (1 - a[..., None]) + np.array(col, np.float32) * a[..., None]).astype(np.uint8)

# ------------------------------------------------------------------ camera animation + transitions
def cam_mix(a, b, k):
    return Cam(lerp(a.pos, b.pos, k), lerp(a.yaw, b.yaw, k), lerp(a.pitch, b.pitch, k), lerp(a.roll, b.roll, k), lerp(a.f, b.f, k))

def cam_kf(t, pts):
    """Eased camera moves: pts=[(t0,Cam[,ease]),...] -> Cam. ease names as in char.kf ('ease','out','in','back','linear')."""
    ez = {'ease': ease, 'linear': lambda k: k, 'in': lambda k: k * k, 'out': lambda k: 1 - (1 - k) ** 2, 'back': back_out, 'snap': lambda k: 1 - (1 - k) ** 4}
    if t <= pts[0][0]: return pts[0][1]
    if t >= pts[-1][0]: return pts[-1][1]
    for a, b in zip(pts, pts[1:]):
        if a[0] <= t <= b[0]: return cam_mix(a[1], b[1], ez[b[2] if len(b) > 2 else 'ease'](seg(t, a[0], b[0])))

def whip_blur(img, k, angle=0.0, length=220):
    """Directional motion blur for whip-pan transitions; k 0..1 = strength (use a bell curve around the cut)."""
    n = int(length * clamp(k)) | 1
    if n < 3: return img
    ker = np.zeros((n, n), np.float32); c = n // 2; dx, dy = math.cos(angle), math.sin(angle)
    cv2.line(ker, (int(c - dx * c), int(c - dy * c)), (int(c + dx * c), int(c + dy * c)), 1.0, 1); ker /= ker.sum()
    return cv2.filter2D(img, -1, ker, borderType=cv2.BORDER_REPLICATE)

def crossfade(a, b, k): k = ease(k); return cv2.addWeighted(a, 1 - k, b, k, 0)
def dip(img, k, col=(0, 0, 0)): k = clamp(k); return (img.astype(np.float32) * (1 - k) + np.array(col, np.float32) * k).astype(np.uint8)

# ------------------------------------------------------------------ 2D VFX
def hit_flash(img, frames_seed, col=(255, 255, 255), strength=0.8, rays=10):
    """frames_seed = frames since impact, or (frames_since, seed). Decays fast; adds seeded radial streaks."""
    k, seed = (frames_seed, 0) if not isinstance(frames_seed, (tuple, list)) else frames_seed
    a = strength * math.exp(-max(0, k) / 2.2)
    if a < 0.01: return img
    out = img.astype(np.float32) * (1 - a) + np.array(col, np.float32) * a
    r = np.random.RandomState(seed); lay = np.zeros((H, W), np.uint8)
    for _ in range(rays):
        ang = r.rand() * 6.283; ln = (0.35 + 0.5 * r.rand()) * H * (1 - 0.5 * min(1, k / 6))
        cv2.line(lay, (W // 2, H // 2), (int(W / 2 + math.cos(ang) * ln), int(H / 2 + math.sin(ang) * ln)), 255, 3 + int(r.rand() * 5), AA)
    lay = cv2.GaussianBlur(lay, (0, 0), 3).astype(np.float32)[..., None] / 255 * a * 0.9
    out = out * (1 - lay) + np.array(col, np.float32) * lay
    return np.clip(out, 0, 255).astype(np.uint8)

def screen_shake(cam, t, amp=0.05, freq=18.0, roll=0.01, seed=0):
    """Return a shaken copy of cam (position jitter in metres + small roll). Pass amp*decay for impacts."""
    ph = seed * 1.7
    dx = amp * (math.sin(t * freq * 6.283 + ph) * 0.6 + math.sin(t * freq * 9.1 + ph * 2) * 0.4)
    dy = amp * (math.sin(t * freq * 7.3 + ph + 1) * 0.6 + math.sin(t * freq * 5.1 + ph) * 0.4)
    p = cam.pos + cam.rt * dx + cam.up * dy
    return Cam(p, cam.yaw, cam.pitch, cam.roll + roll * math.sin(t * freq * 8.0 + ph), cam.f)

def slash_arc(img, p0, p1, col=(255, 60, 60), thickness=26, bend=0.35, prog=1.0, core=(255, 255, 255)):
    """Crescent slash from p0 to p1 (screen px). prog 0..1 reveals along the curve (tail trails behind)."""
    p0 = np.array(p0, float); p1 = np.array(p1, float); d = p1 - p0; L = np.linalg.norm(d) + 1e-6
    ctrl = (p0 + p1) / 2 + np.array([-d[1], d[0]]) / L * L * bend
    ts = np.linspace(0, 1, 40); pts = ((1 - ts)[:, None] ** 2) * p0 + 2 * (1 - ts)[:, None] * ts[:, None] * ctrl + (ts[:, None] ** 2) * p1
    tg = np.gradient(pts, axis=0); nm = np.stack([-tg[:, 1], tg[:, 0]], 1); nm /= (np.linalg.norm(nm, axis=1, keepdims=True) + 1e-6)
    head = clamp(prog); tail = clamp(prog * 1.6 - 0.6)
    vis = (ts >= tail) & (ts <= head)
    if vis.sum() < 3: return img
    prof = np.clip(np.sin(np.pi * (ts - tail) / max(1e-3, head - tail)), 0, 1) ** 0.8
    prof = prof[vis]; q = pts[vis]; n_ = nm[vis]
    def poly(w): return np.concatenate([q + n_ * (prof * w)[:, None], (q - n_ * (prof * w * 0.35)[:, None])[::-1]])
    pad = int(thickness * 4 + 10); x0, y0 = np.floor(q.min(0)).astype(int) - pad; x1, y1 = np.ceil(q.max(0)).astype(int) + pad
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4: return img
    off = np.float32([x0, y0]); out = img.copy(); roi = out[y0:y1, x0:x1].astype(np.float32)
    for w, c, bl, k in ((thickness * 2.4, col, thickness * 0.9, 0.9), (thickness * 1.0, col, 2.0, 1.0), (thickness * 0.45, core, 1.0, 1.0)):
        m = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.fillPoly(m, [np.round((poly(w) - off) * 16).astype(np.int32)], 1.0, AA, 4)
        if bl > 1.5: m = cv2.GaussianBlur(m, (0, 0), bl)
        a = (m * k)[..., None]; roi = roi * (1 - a * 0.85) + np.array(c, np.float32) * a * 0.85 + (roi * 0 if k < 1 else 0)
    out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)
    return out

# ------------------------------------------------------------------ domain themes (v3: directional, no flat colour wash)
THEMES = {
    'normal':       dict(tint=(1, 1, 1), glow=(0, 0, 0), gs=0.0, dim=0.0, vig=0.0, rim=(0.7, -0.5), rimcol=(255, 255, 255)),
    'crimson_rift': dict(tint=(0.55, 0.62, 1.55), glow=(60, 50, 255), gs=0.55, dim=0.5, vig=0.6, rim=(0.8, -0.4), rimcol=(70, 60, 255)),
    'void_glow':    dict(tint=(1.5, 0.55, 1.1), glow=(255, 80, 200), gs=0.6, dim=0.55, vig=0.62, rim=(-0.7, -0.5), rimcol=(255, 110, 225)),
}
_THEME = {'name': 'normal'}

def set_domain_theme(mode='normal'):
    """Select a domain look: 'normal' | 'crimson_rift' | 'void_glow'. Applied by apply_theme(); characters get theme_light()."""
    if mode not in THEMES: raise ValueError('theme %s; options %s' % (mode, list(THEMES)))
    _THEME['name'] = mode; return mode

def tonemap(img, knee=0.82):
    """Soft highlight roll-off so bloom/glows don't clip to flat white."""
    f = img.astype(np.float32) / 255; hi = np.maximum(f - knee, 0) / (1 - knee)
    f = np.where(f > knee, knee + (1 - knee) * (1 - np.exp(-hi * 1.6)) / (1 - math.exp(-1.6)), f)
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)

def apply_theme(img, intensity=1.0, t=0.0, focus=None):
    """Directional domain grade. Shadows take the colour, a light pool sits on `focus` (screen px, default centre-low),
    the rest dims with a vignette centred on the focus. Highlights/faces are preserved. intensity 0..1 ramps in/out."""
    th = THEMES[_THEME['name']]; k = clamp(intensity)
    if _THEME['name'] == 'normal' or k <= 0: return img
    fx_, fy_ = focus if focus is not None else (W * 0.5, H * 0.55)
    f = img.astype(np.float32); luma = f.mean(-1, keepdims=True) / 255
    sh = np.clip(1 - luma * 1.25, 0, 1)
    f = f * (1 + (np.array(th['tint'], np.float32) - 1) * sh * 0.9 * k)
    yy, xx = np.mgrid[0:H:4, 0:W:4].astype(np.float32); d = np.hypot((xx - fx_) / (W * 0.62), (yy - fy_) / (H * 0.36))
    spot = np.clip(1 - d, 0, 1) ** 1.6; spot = cv2.resize(spot, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    pulse = 1 + 0.08 * math.sin(t * 9)
    f = f * (1 - th['dim'] * k * (1 - spot)) + spot ** 1.5 * np.array(th['glow'], np.float32) * th['gs'] * k * pulse * 0.55
    out = tonemap(np.clip(f, 0, 255).astype(np.uint8))
    return vignette(out, th['vig'] * k)

def theme_light(intensity=1.0):
    """kwargs for draw_char so characters share the theme light: rim light, rim colour and a shadow-side tint."""
    th = THEMES[_THEME['name']]; k = clamp(intensity)
    if _THEME['name'] == 'normal' or k <= 0: return {}
    tint = tuple(1 + (v - 1) * 0.35 * k for v in th['tint'])
    return dict(rim=th['rim'], rimcol=tuple(int(v) for v in th['rimcol']), tint=tint, shade=0.45 + 0.15 * k)

# ------------------------------------------------------------------ environment presets
@lru_cache(maxsize=64)
def tex_windows(base, rows=6, cols=4, lit=0.35, seed=0, w=256, h=512):
    r = np.random.RandomState(seed); t = tex_plain(base, w, h, 0.05, seed, 3).astype(np.float32)
    cw, ch = w / cols, h / rows
    for j in range(rows):
        for i in range(cols):
            x0, y0 = int(i * cw + cw * 0.2), int(j * ch + ch * 0.18); x1, y1 = int((i + 1) * cw - cw * 0.2), int((j + 1) * ch - ch * 0.22)
            on = r.rand() < lit
            col = (110, 215, 255) if on else tuple(float(v) for v in (hx('3a4a66') if r.rand() < 0.6 else hx('2c384f')))
            cv2.rectangle(t, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), tuple(float(v) * 0.45 for v in base), -1)
            cv2.rectangle(t, (x0, y0), (x1, y1), col, -1)
            if not on: cv2.line(t, (x0, y0), (x1, y0 + (y1 - y0) // 3), tuple(c + 25 for c in col), 2, AA)
            cv2.rectangle(t, (x0 - 5, y1 + 3), (x1 + 5, y1 + 8), tuple(min(255, float(v) * 1.25) for v in base), -1)
    return np.clip(t, 0, 255).astype(np.uint8)

@lru_cache(maxsize=8)
def tex_crowd(seed=0, w=512, h=128):
    r = np.random.RandomState(seed); t = np.zeros((h, w, 3), np.float32); t[:] = hx('1b1d2e')
    pal = [hx(c) for c in ('c9533a', '3a6fb0', 'e8d27a', 'e8e8f0', '4a9a5a', 'b05aa0', '7a6a5a')]
    for row in range(5):
        for x in range(0, w, 11):
            cx, cy = x + r.randint(-3, 4), 16 + row * 22 + r.randint(-3, 4); col = pal[r.randint(len(pal))]
            cv2.circle(t, (cx, cy + 6), 7, tuple(float(v) for v in col), -1, AA); cv2.circle(t, (cx, cy - 4), 5, tuple(float(v) for v in hx('e0b890')), -1, AA)
    return np.clip(t, 0, 255).astype(np.uint8)

def env_street(fr, cam, seed=1, time='day', length=80, q=None):
    """Z-ordered street: sky -> ground (road+sidewalks) -> far skyline/end building -> side buildings (far->near) -> your props/characters.
    Pass your own SceneQueue `q` to keep drawing into it (then flush() yourself and call apply_fog(fr, **env['fog'])); without q it flushes + fogs itself."""
    own = q is None; q = q or SceneQueue(fr, cam)
    r = np.random.RandomState(seed); zn = cam.pos[2] + 0.4
    tops = {'day': (hx('4f9de0'), hx('d4ecf7')), 'dusk': (hx('3a3f8a'), hx('f2a05a')), 'night': (hx('080c1c'), hx('1c2a4c'))}
    top, bot = tops[time]; sky(fr, top, bot)
    amb = {'day': (0.92, 0.92, 0.95), 'dusk': (0.75, 0.68, 0.85), 'night': (0.38, 0.42, 0.6)}[time]
    litp = {'day': 0.15, 'dusk': 0.5, 'night': 0.8}[time]; zg = length + 3
    pal = [hx(c) for c in ('b9a58a', 'a8625a', '8a9bb0', 'c9b27a', '7a8a6a', 'd7c9b0')]
    asph = tex_plain(hx('4a4d55'), cells=6); side = tex_checker(hx('b8b2a6'), hx('aaa497'), 4, 512); dash = tex_plain(hx('f0f0e8'))
    q.quad([(-3.5, 0, zg), (3.5, 0, zg), (3.5, 0, zn), (-3.5, 0, zn)], asph, L_GROUND, rep=(1, 10), amb=amb)
    q.quad([(3.5, 0, zg), (6.5, 0, zg), (6.5, 0, zn), (3.5, 0, zn)], side, L_GROUND, rep=(1, 24), amb=amb)
    q.quad([(-6.5, 0, zg), (-3.5, 0, zg), (-3.5, 0, zn), (-6.5, 0, zn)], side, L_GROUND, rep=(1, 24), amb=amb)
    for zz in range(int(zn) + 1, length, 6):
        q.quad([(-0.1, 0.01, zz + 2.6), (0.1, 0.01, zz + 2.6), (0.1, 0.01, zz), (-0.1, 0.01, zz)], dash, L_GROUND, amb=(1, 1, 1))
    for k in range(6):   # distant skyline behind the end block (never overlaps the road: sits beyond zg)
        w = r.uniform(7, 12); q.box((-24 + k * 9.5 + r.uniform(-1, 1), 0, length + 14 + r.uniform(0, 6)), (w, r.uniform(14, 30), 6), tex_windows(pal[r.randint(len(pal))], 8, 4, litp, 40 + k), tex_plain(hx('777b84')), L_FAR, amb=amb, olw=2)
    q.box((0, 0, length + 6), (34, 18, 6), tex_windows(pal[2], 7, 12, litp, 5), tex_plain(hx('777b84')), L_FAR, amb=amb, olw=3)
    z = length
    while z > -6:
        for sd in (-1, 1):
            wz = r.uniform(6, 11); hh = r.uniform(6, 15); col = pal[r.randint(len(pal))]
            q.box((sd * 11.0, 0, z - wz / 2), (9.0, hh, wz), tex_windows(col, max(2, int(hh / 2.6)), max(2, int(wz / 2.4)), litp, int(z * 7 + sd) % 997), tex_plain(hx('777b84')), L_SIDE, amb=amb, olw=3)
        z -= r.uniform(6, 11) + r.uniform(0, 1.2)
    fog = dict(col=tuple(int(v) for v in bot), near=22.0, far=float(length + 12), strength=0.75)
    if own: q.flush(); apply_fog(fr, **fog)
    return dict(amb=amb, fog=fog, queue=q)

def env_arena(fr, cam, seed=3, lights_on=True, q=None):
    """Night arena, z-ordered: sky -> floor -> back stands (far) -> floodlights -> side stands -> your scene. Same q/flush contract as env_street."""
    own = q is None; q = q or SceneQueue(fr, cam); zn = cam.pos[2] + 0.4
    sky(fr, hx('070b1c'), hx('1c2a55'))
    flood = [Light((sx * 12, 16, 36), (1.0, 0.95, 0.85), 0.5, 30, spot=(-sx * 0.3, -0.75, -0.55), cone=(0.55, 0.9)) for sx in (-1, 1)] + \
            [Light((sx * 5, 16, 36), (1.0, 0.95, 0.85), 0.45, 30, spot=(-sx * 0.15, -0.75, -0.6), cone=(0.55, 0.9)) for sx in (-1, 1)] if lights_on else []
    amb = (0.42, 0.46, 0.62); crowd = tex_crowd(seed); dark = tex_plain(hx('15172a'))
    q.quad([(-16, 0, 36), (16, 0, 36), (16, 0, zn), (-16, 0, zn)], tex_checker(hx('9a9588'), hx('8d887c'), 6, 512), L_GROUND, rep=(3, 5), lights=flood, amb=amb)
    q.quad([(-7, 0.01, 22), (7, 0.01, 22), (7, 0.01, 8), (-7, 0.01, 8)], tex_rings(hx('9a9588'), hx('7e7a70'), n=5), L_GROUND, lights=flood, amb=amb, alpha=0.9)
    for i in range(10):
        q.box((0, 0, 34 + i * 1.7), (40, 1.3 + 0.9 * i, 1.7), crowd, dark, L_FAR, lights=flood, amb=amb, olw=2, rep_side=(3, 1))
    for sx in (-1, 1):
        for i in range(10):
            q.box((sx * (16 + i * 1.7), 0, 15), (1.7, 1.3 + 0.9 * i, 42), crowd, dark, L_SIDE, lights=flood, amb=amb, olw=2, rep_side=(5, 1))
    if lights_on:
        def glows():
            for sx in (-1, 1):
                for off in (0, 7):
                    p = np.array([sx * (12 - off * 0.7), 16, 36.0]); sx_, sy_, z_ = cam.proj(p)
                    if z_ > 0.5:
                        glow_spot(fr.img, sx_, sy_, 150, (255, 245, 220), 0.9)
                        light_patch(fr.img, cam, [p + [-0.4, 0, 0], p + [0.4, 0, 0], (sx * (6 - off * 0.3) + 4, 0, 14), (sx * (6 - off * 0.3) - 4, 0, 14)], (230, 240, 255), 0.10, 30, grad=(1.0, 0.25))
        q.add(1000, glows, L_SIDE)    # after stands, before scene objects
    fog = dict(col=(60, 40, 30), near=24.0, far=60.0, strength=0.35)
    if own: q.flush()
    return dict(lights=flood, amb=amb, fog=fog, queue=q)
