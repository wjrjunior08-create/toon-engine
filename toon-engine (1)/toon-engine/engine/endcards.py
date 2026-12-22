"""toon endcards: animated like/subscribe CTA (1.5-2 s, everything moves; no dead hold)."""
import math, numpy as np, cv2
from core import *
from char import draw_char
from anim import impact_squash
from subs import text_over

def _rrect(img, x0, y0, x1, y1, r, col, outline=OUTLINE, ow=6):
    for pad, c in ((ow, outline), (0, col)):
        cv2.rectangle(img, (x0 - pad + r, y0 - pad), (x1 + pad - r, y1 + pad), c, -1, AA); cv2.rectangle(img, (x0 - pad, y0 - pad + r), (x1 + pad, y1 + pad - r), c, -1, AA)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)): cv2.circle(img, (cx, cy), r + pad, c, -1, AA)

def _heart(img, cx, cy, s, col):
    pts = []
    for a in np.linspace(0, 2 * math.pi, 60):
        x = 16 * math.sin(a) ** 3; y = 13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a); pts.append((cx + x * s, cy - y * s))
    p = np.array(pts, np.int32); cv2.fillPoly(img, [p], OUTLINE, AA); cv2.polylines(img, [p], True, OUTLINE, 10, AA); cv2.fillPoly(img, [(np.array(pts) * 0.96 + np.array([cx, cy]) * 0.04).astype(np.int32)], col, AA)

def _bell(img, cx, cy, s, ang):
    lay = np.zeros((300, 300, 4), np.uint8); c = (150, 150)
    body = np.array([(c[0] - 70, c[1] + 55), (c[0] - 50, c[1] - 10), (c[0] - 25, c[1] - 60), (c[0] + 25, c[1] - 60), (c[0] + 50, c[1] - 10), (c[0] + 70, c[1] + 55)], np.int32)
    cv2.fillPoly(lay, [body], OUTLINE + (255,), AA); cv2.polylines(lay, [body], True, OUTLINE, 14, AA); cv2.fillPoly(lay, [(c + (body - c) * 0.9).astype(np.int32)], hx('ffd04a') + (255,), AA)
    cv2.circle(lay, (c[0], c[1] + 68), 14, OUTLINE + (255,), -1, AA); cv2.circle(lay, (c[0], c[1] + 68), 9, hx('ffd04a') + (255,), -1, AA)
    M = cv2.getRotationMatrix2D((c[0], c[1] - 60), ang, s); lay = cv2.warpAffine(lay, M, (300, 300))
    x0, y0 = int(cx - 150), int(cy - 150); xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + 300), min(H, y0 + 300)
    if xb <= xa or yb <= ya: return
    sp = lay[ya - y0:yb - y0, xa - x0:xb - x0]; a = sp[..., 3:4].astype(np.float32) / 255; img[ya:yb, xa:xb] = (img[ya:yb, xa:xb] * (1 - a) + sp[..., :3] * a).astype(np.uint8)

def cta_frame(t, dur=1.8, protag=None, bg_a='2a1a5a', bg_b='0e0a24', accent=(60, 220, 255)):
    """Frame of the CTA at time t (0..dur). protag = draw_char kwargs for the mascot. Timeline: pop 'CURTE' 0.05, heart slam 0.3,
    'SE INSCREVE' 0.45, cursor click 0.95, button->INSCRITO + bell ring 1.05-1.8, confetti throughout, mascot bounces/waves."""
    t = clamp(t, 0, dur); tt = np.linspace(0, 1, H)[:, None, None]
    img = (np.array(hx(bg_a), np.float32) * (1 - tt) + np.array(hx(bg_b), np.float32) * tt).repeat(W, 1).astype(np.uint8)
    ang0 = t * 0.9; ray = np.zeros((H, W), np.uint8)
    for k in range(14):
        a = ang0 + k * 2 * math.pi / 14; p1 = (540 + math.cos(a + 0.09) * 1500, 860 + math.sin(a + 0.09) * 1500); p2 = (540 + math.cos(a - 0.09) * 1500, 860 + math.sin(a - 0.09) * 1500)
        cv2.fillPoly(ray, [np.array([(540, 860), p1, p2], np.int32)], 255, AA)
    ray = cv2.GaussianBlur(ray, (0, 0), 6).astype(np.float32)[..., None] / 255 * 0.12
    img = np.clip(img.astype(np.float32) * (1 - ray) + 255 * ray, 0, 255).astype(np.uint8)
    glow_spot(img, 540, 900, 700, (255, 140, 70), 0.3)
    fr = Frame(); fr.img = img; cam = Cam((0, 1.3, 0), target=(0, 1.15, 5.0), f=1000)
    bounce = 0.04 * math.sin(t * 9) ; sq = impact_squash(t, 0.05, -0.2) + impact_squash(t, 0.3, -0.12) + bounce
    kw = dict(arms=((0.15, 0.9), (-0.85 + 0.12 * math.sin(t * 12), 1.0)), mouth=0.9, brow=-0.2, cheek=0.5, squash=sq, aura_col=(255, 140, 40), aura_pulse=0.6)
    kw.update(protag or {}); y_up = 0.12 * abs(math.sin(t * 5.5))
    draw_char(fr, cam, (0, y_up, 3.6), **kw); img = fr.img
    img = text_over(img, 'CURTE', 300, 150, (255, 255, 255), 11, 0.3 + 0.7 * back_out(seg(t, 0.05, 0.4)), -5 * (1 - ease(seg(t, 0.05, 0.4))))
    hs = 7 + 10 * (1 - back_out(seg(t, 0.3, 0.6))) * (t > 0.3) + 0.6 * math.sin(t * 10)
    if t > 0.28: _heart(img, 540, 1250, hs if t < 0.6 else 7 + 0.6 * math.sin(t * 10), (60, 60, 255))
    img = text_over(img, 'E SE INSCREVE', 450, 100, accent, 9, 0.3 + 0.7 * back_out(seg(t, 0.45, 0.8)), 3 * (1 - ease(seg(t, 0.45, 0.8))))
    pressed = t > 1.05; by = 1520 + (14 if 0.95 < t < 1.1 else 0)
    if t > 0.7:
        k = back_out(seg(t, 0.7, 1.0)); w2 = int(250 * k)
        _rrect(img, 540 - w2, by - int(62 * k), 540 + w2, by + int(62 * k), 40, (150, 150, 160) if pressed else (40, 30, 230))
        if k > 0.9: img = text_over(img, 'INSCRITO' if pressed else 'INSCREVER-SE', by - 6, 52, (255, 255, 255), 5)
    if t > 0.75:
        ck = ease(seg(t, 0.75, 0.97)); cx_ = 1000 - 420 * ck + (0 if t < 1.1 else 80 * ease(seg(t, 1.1, 1.4))); cy_ = 1750 - 210 * ck + (0 if t < 1.1 else 70 * ease(seg(t, 1.1, 1.4)))
        cv2.fillPoly(img, [np.array([(cx_, cy_), (cx_ + 36, cy_ + 112), (cx_ + 50, cy_ + 72), (cx_ + 92, cy_ + 66)], np.int32)], (255, 255, 255), AA)
        cv2.polylines(img, [np.array([(cx_, cy_), (cx_ + 36, cy_ + 112), (cx_ + 50, cy_ + 72), (cx_ + 92, cy_ + 66)], np.int32)], True, OUTLINE, 5, AA)
    if t > 1.05: _bell(img, 880, 1300, 0.9, 28 * math.sin((t - 1.05) * 20) * math.exp(-(t - 1.05) * 1.6))
    r = np.random.RandomState(11)
    for i in range(70):
        s0 = r.uniform(0.1, 1.0); x0 = r.uniform(0, W); sp = r.uniform(500, 1100); col = [(60, 60, 255), (60, 220, 255), (255, 255, 255), (90, 255, 130), (255, 150, 60)][i % 5]
        tp = t - s0 * 0.4
        if tp > 0.1:
            x = x0 + 60 * math.sin(tp * 6 + i); y = -40 + sp * tp
            if y < H + 20: cv2.rectangle(img, (int(x) - 7, int(y) - 4), (int(x) + 7, int(y) + 4), col, -1)
    return vignette(bloom(img, 205, 18, 0.3), 0.35)
