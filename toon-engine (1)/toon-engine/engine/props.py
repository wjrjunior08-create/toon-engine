"""toon props: recognisable cart, sink (basin/faucet/crack), plates with thickness, sponge, slipper."""
import math, numpy as np, cv2
from functools import lru_cache
from core import *

@lru_cache(maxsize=8)
def tex_grid(step=32, size=256, col=(196, 204, 210), thick=4):
    t = np.zeros((size, size, 4), np.uint8)
    for k in range(0, size + 1, step): cv2.line(t, (k, 0), (k, size), col + (255,), thick); cv2.line(t, (0, k), (size, k), col + (255,), thick)
    return t

def _R(base, yaw, x, y, z):
    c, s = math.cos(yaw), math.sin(yaw); return (base[0] + x * c + z * s, base[1] + y, base[2] - x * s + z * c)

def shopping_cart(q, pos, yaw=0.0, LS=(), amb=(0.6, 0.6, 0.65), items=True, w=0.6, d=0.95):
    """Wire basket (alpha grid on 4 sides + tray), rails, frame legs, handle and 4 wheels. pos = floor centre."""
    grid = tex_grid(); metal = tex_plain(hx('b8c0c8')); dark = tex_plain(hx('3a3d46'))
    y0, y1 = 0.42, 0.80; hw, hd = w / 2, d / 2; b = pos
    q.quad([_R(b, yaw, -hw, y0, -hd), _R(b, yaw, hw, y0, -hd), _R(b, yaw, hw, y0, hd), _R(b, yaw, -hw, y0, hd)], tex_plain(hx('9aa2aa')), lights=LS, amb=amb, outline=OUTLINE, olw=2)
    if items:
        for i, (cx_, cz_, col) in enumerate(((-0.1, -0.15, 'c9533a'), (0.12, 0.05, '4a9a5a'), (-0.08, 0.25, 'e8d27a'))):
            q.box(_R(b, yaw, cx_, y0, cz_), (0.22, 0.2 + 0.05 * i, 0.2), tex_plain(hx(col)), yaw=yaw, lights=LS, amb=amb, olw=3)
    for (xa, za, xb, zb) in ((-hw, -hd, hw, -hd), (hw, -hd, hw, hd), (hw, hd, -hw, hd), (-hw, hd, -hw, -hd)):
        q.quad([_R(b, yaw, xa, y1, za), _R(b, yaw, xb, y1, zb), _R(b, yaw, xb, y0, zb), _R(b, yaw, xa, y0, za)], grid, rep=(2, 1), lights=LS, amb=amb)
        q.box(_R(b, yaw, (xa + xb) / 2, y1 - 0.015, (za + zb) / 2), (max(abs(xb - xa), 0.04), 0.03, max(abs(zb - za), 0.04)), metal, yaw=yaw, lights=LS, amb=amb, olw=2)
    for sx in (-1, 1):
        for sz in (-1, 1):
            q.box(_R(b, yaw, sx * hw * 0.85, 0.06, sz * hd * 0.85), (0.03, y0 - 0.06, 0.03), metal, yaw=yaw, lights=LS, amb=amb, olw=2)
    q.box(_R(b, yaw, 0, y1 + 0.12, -hd - 0.03), (w + 0.08, 0.035, 0.035), dark, yaw=yaw, lights=LS, amb=amb, olw=3)
    for sx in (-1, 1): q.box(_R(b, yaw, sx * (hw + 0.02), y1 - 0.02, -hd - 0.03), (0.03, 0.16, 0.035), metal, yaw=yaw, lights=LS, amb=amb, olw=2)
    def wheels():
        for sx in (-1, 1):
            for sz in (-1, 1):
                p = np.array(_R(b, yaw, sx * hw * 0.85, 0.045, sz * hd * 0.85)); px, py, z = q.cam.proj(p)
                if z > 0.4:
                    r = max(3, int(q.cam.f * 0.045 / z)); cv2.circle(q.fr.img, (int(px), int(py)), r, OUTLINE, -1, AA); cv2.circle(q.fr.img, (int(px), int(py)), int(r * 0.55), hx('9aa2aa'), -1, AA)
    q.custom(_R(b, yaw, 0, 0.05, -hd), wheels)

def kitchen_sink(q, pos, LS=(), amb=(0.6, 0.6, 0.65), w=2.0, d=0.8, split=0.0, yaw=0.0):
    """Cabinet + counter slabs around a REAL recessed basin (inner walls + floor), faucet with spout and handle. pos = floor centre of the counter.
    split>0 separates the counter in two halves (pair with crack_decal). Returns dict(basin=(cx,cz,w,d), top_y)."""
    wood = tex_planks(hx('9a6a3a'), rows=5); top = tex_plain(hx('e8e0d0')); steel = tex_plain(hx('8a96a6')); H_ = 0.95; th = 0.05
    bw, bd = 1.0, 0.55
    for sg in (-1, 1):
        q.box(_R(pos, yaw, sg * ((w / 4) + 0.1 * split), 0, 0), (w / 2, H_ - th, d), wood, top, yaw=yaw + sg * 0.09 * split, lights=LS, amb=amb, olw=5)
    if split < 0.02:
        for (x_, z_, ww, dd) in ((0, -(bd + (d - bd) / 2) / 2 - 0.0, w, (d - bd) / 2), (0, (bd + (d - bd) / 2) / 2, w, (d - bd) / 2),
                                 (-(bw + (w - bw) / 2) / 2, 0, (w - bw) / 2, bd), ((bw + (w - bw) / 2) / 2, 0, (w - bw) / 2, bd)):
            q.box(_R(pos, yaw, x_, H_ - th, z_), (ww, th, dd), top, top, yaw=yaw, lights=LS, amb=amb, olw=3)
        yb = H_ - 0.28; hbw, hbd = bw / 2, bd / 2
        q.quad([_R(pos, yaw, -hbw, yb, -hbd), _R(pos, yaw, hbw, yb, -hbd), _R(pos, yaw, hbw, yb, hbd), _R(pos, yaw, -hbw, yb, hbd)], steel, lights=LS, amb=amb, outline=OUTLINE, olw=2)
        for (xa, za, xb, zb) in ((-hbw, hbd, hbw, hbd), (-hbw, -hbd, hbw, -hbd), (-hbw, -hbd, -hbw, hbd), (hbw, -hbd, hbw, hbd)):
            q.quad([_R(pos, yaw, xa, H_, za), _R(pos, yaw, xb, H_, zb), _R(pos, yaw, xb, yb, zb), _R(pos, yaw, xa, yb, za)], tex_plain(hx('6e7a8a')), lights=LS, amb=amb, outline=OUTLINE, olw=2)
        q.box(_R(pos, yaw, 0, H_, hbd + 0.12), (0.06, 0.05, 0.06), steel, lights=LS, amb=amb, olw=2)
        q.box(_R(pos, yaw, 0, H_ + 0.05, hbd + 0.12), (0.045, 0.28, 0.045), steel, lights=LS, amb=amb, olw=2)
        q.box(_R(pos, yaw, 0, H_ + 0.30, hbd + 0.02), (0.045, 0.045, 0.2), steel, lights=LS, amb=amb, olw=2)
        for sx in (-1, 1): q.box(_R(pos, yaw, sx * 0.1, H_ + 0.05, hbd + 0.12), (0.04, 0.1, 0.04), tex_plain(hx('c04040') if sx < 0 else hx('4060c0')), lights=LS, amb=amb, olw=2)
    return dict(basin=(pos[0], pos[2], bw, bd), top_y=H_, floor_y=H_ - 0.28)

def crack_decal(img, cam, P, prog, seed=3, width=7, col=(12, 10, 22)):
    """Jagged crack across a face P=[tl,tr,br,bl] (world), revealed top->bottom by prog 0..1, tapering, with a lighter edge."""
    if prog <= 0: return
    r = np.random.RandomState(seed); P = np.array(P, float); n = 14; k = int(n * clamp(prog)) + 1
    pts = []
    for i in range(k + 1):
        v = min(1.0, i / n); u = 0.5 + (r.rand() - 0.5) * 0.16 * (1 if i % 2 else -1) * (1 - v * 0.3)
        w3 = (P[0] * (1 - u) + P[1] * u) * (1 - v) + (P[3] * (1 - u) + P[2] * u) * v
        sx, sy, z = cam.proj(w3); pts.append((sx, sy))
    pts = np.array(pts, np.int32)
    for j in range(len(pts) - 1):
        wd = max(2, int(width * (1 - j / n * 0.6))); cv2.line(img, tuple(pts[j]), tuple(pts[j + 1]), (230, 230, 235), wd + 3, AA); cv2.line(img, tuple(pts[j]), tuple(pts[j + 1]), col, wd, AA)

def plate(img, cam, pos, r=0.115, clean=1.0, t=0.0, thickness=0.022, tilt=None):
    """Plate with visible thickness (rim band, well, shading). clean 0..1 fades grease blotches and adds a shine."""
    sx, sy, z = cam.proj(np.array(pos, float))
    if z < 0.4: return
    rx = cam.f * r / z; hor = math.hypot(pos[0] - cam.pos[0], pos[2] - cam.pos[2]) + 1e-3
    ratio = tilt if tilt is not None else clamp(abs(cam.pos[1] - pos[1]) / hor * 1.1, 0.14, 0.95); ry = rx * ratio; th = max(2, cam.f * thickness / z)
    c = (int(sx), int(sy))
    for k in range(int(th), -1, -1): cv2.ellipse(img, (c[0], int(c[1] + k)), (int(rx + 2), int(ry + 2)), 0, 0, 360, OUTLINE if k in (0, int(th)) else hx('b8bcc6'), -1, AA)
    cv2.ellipse(img, c, (int(rx), int(ry)), 0, 0, 360, hx('f4f6fa'), -1, AA)
    cv2.ellipse(img, (c[0], c[1] + int(ry * 0.06)), (int(rx * 0.68), int(ry * 0.64)), 0, 0, 360, hx('dfe3ea'), -1, AA)
    cv2.ellipse(img, (c[0], c[1] + int(ry * 0.1)), (int(rx * 0.62), int(ry * 0.58)), 0, 0, 360, hx('f8f9fc'), -1, AA)
    if clean < 0.98:
        rr = np.random.RandomState(int(pos[0] * 100 + pos[2] * 10) % 997); lay = np.zeros(img.shape[:2], np.float32)
        for _ in range(5): cv2.ellipse(lay, (int(c[0] + rr.randint(-int(rx * .45), int(rx * .45) + 1)), int(c[1] + rr.randint(-int(ry * .3), int(ry * .3) + 1))), (int(rx * rr.uniform(.12, .28)), int(ry * rr.uniform(.1, .25))), rr.randint(0, 180), 0, 360, 1.0, -1, AA)
        lay = cv2.GaussianBlur(lay, (0, 0), max(1, rx * 0.04)) * (1 - clean)
        img[:] = (img.astype(np.float32) * (1 - lay[..., None] * 0.8) + np.array(hx('6a4a22'), np.float32) * lay[..., None] * 0.8).astype(np.uint8)
    if clean > 0.85: cv2.ellipse(img, (c[0] - int(rx * 0.25), c[1] - int(ry * 0.2)), (int(rx * 0.35), int(ry * 0.25)), -10, 190, 290, (255, 255, 255), max(2, int(rx * 0.05)), AA)

def sponge(img, p, angle=0.0, scale=1.0):
    """Yellow sponge with green scrub layer and pores, held AT point p (hand px), rotated by angle (deg)."""
    w, h = int(70 * scale), int(44 * scale); lay = np.zeros((h * 3, w * 3, 4), np.uint8); c = (w * 3 // 2, h * 3 // 2)
    def rr(col, pad, y0, y1):
        cv2.rectangle(lay, (c[0] - w // 2 - pad, c[1] + y0 - pad), (c[0] + w // 2 + pad, c[1] + y1 + pad), col + (255,), -1, AA)
    rr(OUTLINE, int(4 * scale), -h // 2, h // 2); rr(hx('f0d030'), 0, -h // 2, h // 6); rr(hx('3a9a50'), 0, h // 6, h // 2)
    for i in range(6): cv2.circle(lay, (c[0] - w // 2 + int((i + 0.5) * w / 6), c[1] - h // 4), max(1, int(3 * scale)), hx('c8a820') + (255,), -1, AA)
    M = cv2.getRotationMatrix2D(c, angle, 1.0); lay = cv2.warpAffine(lay, M, (lay.shape[1], lay.shape[0]))
    x0, y0 = int(p[0] - c[0]), int(p[1] - c[1]); xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + lay.shape[1]), min(H, y0 + lay.shape[0])
    if xb <= xa or yb <= ya: return
    s = lay[ya - y0:yb - y0, xa - x0:xb - x0]; a = s[..., 3:4].astype(np.float32) / 255
    img[ya:yb, xa:xb] = (img[ya:yb, xa:xb] * (1 - a) + s[..., :3] * a).astype(np.uint8)

def slipper(img, p, angle=0.0, scale=1.0):
    """Flip-flop style slipper: sole with heel taper, thick blue strap and toe post. p = hand px (grip point), angle in deg."""
    L, Wd = int(240 * scale), int(110 * scale); lay = np.zeros((L * 2, L * 2, 4), np.uint8); c = (L, L)
    def sole(pad, col):
        pts = np.array([(c[0] - L // 2 - pad, c[1]), (c[0] - L // 2 + 18 * scale, c[1] - Wd // 2 - pad // 2), (c[0] + L // 4, c[1] - Wd // 2 - pad), (c[0] + L // 2 + pad, c[1] - Wd // 4), (c[0] + L // 2 + pad, c[1] + Wd // 4), (c[0] + L // 4, c[1] + Wd // 2 + pad), (c[0] - L // 2 + 18 * scale, c[1] + Wd // 2 + pad // 2)], np.int32)
        cv2.fillPoly(lay, [pts], col + (255,), AA)
    sole(int(6 * scale), OUTLINE); sole(0, hx('e8c07a'))
    cv2.ellipse(lay, (c[0] - int(L * 0.12), c[1]), (int(L * 0.25), int(Wd * 0.3)), 0, 0, 360, hx('d4a85e') + (255,), -1, AA)
    for pad, col in ((int(6 * scale), OUTLINE), (0, hx('3a8fe0'))):
        cv2.ellipse(lay, (c[0] + int(L * 0.12), c[1]), (int(L * 0.22 + pad), int(Wd * 0.46 + pad)), 0, 195, 345, col + (255,), int(26 * scale) + pad * 2, AA)
    cv2.circle(lay, (c[0] + int(L * 0.34), c[1]), int(8 * scale), hx('2a64b0') + (255,), -1, AA)
    M = cv2.getRotationMatrix2D(c, angle, 1.0); lay = cv2.warpAffine(lay, M, (lay.shape[1], lay.shape[0]))
    x0, y0 = int(p[0] - c[0]), int(p[1] - c[1]); xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + lay.shape[1]), min(H, y0 + lay.shape[0])
    if xb <= xa or yb <= ya: return
    s = lay[ya - y0:yb - y0, xa - x0:xb - x0]; a = s[..., 3:4].astype(np.float32) / 255
    img[ya:yb, xa:xb] = (img[ya:yb, xa:xb] * (1 - a) + s[..., :3] * a).astype(np.uint8)
