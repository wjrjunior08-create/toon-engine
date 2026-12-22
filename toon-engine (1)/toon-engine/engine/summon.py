"""toon summon: sigil + summoned creature. Real RGBA PNG first, articulated geometric fallback if the file is missing; always inside safe bounds."""
import os, math, numpy as np, cv2
from core import *
from core import _load_png
from char import draw_char

def draw_sigil(img, cx, cy, r, t, col=(255, 240, 150), a=1.0, spokes=8):
    """Spinning glowing ring + spokes (original design). Returns a new image."""
    if r < 6 or a <= 0: return img
    x0, y0, x1, y1 = int(max(0, cx - r * 1.8)), int(max(0, cy - r * 1.8)), int(min(W, cx + r * 1.8)), int(min(H, cy + r * 1.8))
    if x1 <= x0 or y1 <= y0: return img
    lay = np.zeros((y1 - y0, x1 - x0), np.float32); c = (int(cx - x0), int(cy - y0))
    cv2.circle(lay, c, int(r), 1.0, max(3, int(r * 0.06)), AA); cv2.circle(lay, c, int(r * 0.72), 1.0, max(2, int(r * 0.03)), AA)
    for k in range(spokes):
        ang = t * 1.6 + k * 2 * math.pi / spokes
        p1 = (c[0] + math.cos(ang) * r * 0.72, c[1] + math.sin(ang) * r * 0.72); p2 = (c[0] + math.cos(ang) * r * 1.22, c[1] + math.sin(ang) * r * 1.22)
        cv2.line(lay, c, (int(p1[0]), int(p1[1])), 1.0, max(2, int(r * 0.03)), AA)
        cv2.circle(lay, (int(p2[0]), int(p2[1])), max(3, int(r * 0.09)), 1.0, -1, AA)
        cv2.line(lay, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), 1.0, max(2, int(r * 0.03)), AA)
    glow = cv2.GaussianBlur(lay, (0, 0), r * 0.08 + 1); m = np.clip(lay + glow * 0.9, 0, 1)[..., None] * a
    roi = img[y0:y1, x0:x1].astype(np.float32); out = img.copy()
    out[y0:y1, x0:x1] = np.clip(roi * (1 - m * 0.5) + np.array(col, np.float32) * m, 0, 255).astype(np.uint8)
    return out

def draw_summon(fr, cam, pos, h, png=None, t=0.0, appear=1.0, sigil_col=(255, 240, 150), look_kw=None, safe=True, margin=36, flip=False):
    """Draw sigil (behind) + creature. `appear` 0..1 scales it in with overshoot. Uses `png` (RGBA) when it exists, else the
    articulated capsule colossus (bulk>1). Never disappears: height is floored, position clamped with safe_pos."""
    ap = clamp(appear); hh = max(0.35, h * (back_out(ap) if ap < 1 else 1.0))
    have = bool(png) and os.path.exists(png)
    if have:
        sp = _load_png(png); w_m = hh * sp.shape[1] / sp.shape[0]
    else: w_m = 0.55 * hh
    if safe: pos, hh = safe_pos(cam, pos, w_m + 0.3, hh, margin)
    sx, sy, z = cam.proj(np.array(pos, float))
    if z < 0.4: return
    top = (sx, sy - hh * cam.f / z * 1.04)
    fr.img[:] = draw_sigil(fr.img, top[0], top[1] - 0.12 * hh * cam.f / z, cam.f / z * 0.32 * hh * ap, t, sigil_col, ap)
    if have: draw_sprite(fr, cam, pos, png, hh, flip=flip, shadow=True)
    else:
        kw = dict(h=hh, skin='dfe5ee', shirt='e9eef5', pants='2a3040', boots='dfe5ee', hat='horns', eye_col='40e8ff', eye_glow=1.0, aura_col='a0f0ff', bulk=1.7, mouth=0.8, brow=0.3)
        kw.update(look_kw or {}); draw_char(fr, cam, pos, flip=flip, **kw)
