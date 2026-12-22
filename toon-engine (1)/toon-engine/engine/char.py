"""toon character: pill body, big oval head, thin tapered limbs, thick dark outline, soft shading. Billboard at 3D pos."""
import numpy as np, cv2, math
from core import *

SKIN = hx('f1c9a0'); OL = OUTLINE

def _c(v):
    """hex string or BGR tuple -> BGR int tuple"""
    return hx(v) if isinstance(v, str) else tuple(int(x) for x in v)

EASES = {'ease': ease, 'linear': lambda k: k, 'in': lambda k: k * k, 'out': lambda k: 1 - (1 - k) ** 2,
         'back': lambda k: back_out(k), 'hold': lambda k: 0.0 if k < 1 else 1.0, 'snap': lambda k: 1 - (1 - k) ** 4}

def kf(t, pts):
    """Keyframes: pts=[(t0,v0[,ease]),(t1,v1[,ease])...]; v float/tuple/list (nested ok). The ease name on the END key shapes
    that segment: 'ease' (default), 'linear', 'in', 'out', 'back' (overshoot), 'snap', 'hold'."""
    if t <= pts[0][0]: return pts[0][1]
    if t >= pts[-1][0]: return pts[-1][1]
    for a, b in zip(pts, pts[1:]):
        if a[0] <= t <= b[0]:
            fn = EASES[b[2]] if len(b) > 2 else ease
            return _lerp_any(a[1], b[1], fn(seg(t, a[0], b[0])))
    return pts[-1][1]

def _lerp_any(a, b, k):
    if isinstance(a, (tuple, list, np.ndarray)):
        return tuple(_lerp_any(x, y, k) for x, y in zip(a, b))
    return a + (b - a) * k

def _limb(layer, p0, p1, r0, r1, col, olw):
    p0 = np.array(p0, float); p1 = np.array(p1, float)
    d = p1 - p0; L = np.linalg.norm(d) + 1e-6; n = np.array([-d[1], d[0]]) / L
    for pad, c in ((olw, OL), (0, col)):
        poly = np.array([p0 + n * (r0 + pad), p1 + n * (r1 + pad), p1 - n * (r1 + pad), p0 - n * (r0 + pad)])
        cv2.fillConvexPoly(layer, np.round(poly * 8).astype(np.int32), c, AA, 3)
        cv2.circle(layer, tuple(np.round(p0 * 8).astype(int)), int(round((r0 + pad) * 8)), c, -1, AA, 3)
        cv2.circle(layer, tuple(np.round(p1 * 8).astype(int)), int(round((r1 + pad) * 8)), c, -1, AA, 3)

def _ik(a, b, l1, l2, bend):
    d = np.array(b, float) - a; L = min(np.linalg.norm(d), l1 + l2 - 1e-3); L = max(L, abs(l1 - l2) + 1e-3)
    ang = math.atan2(d[1], d[0]); c = (l1 * l1 + L * L - l2 * l2) / (2 * l1 * L)
    t = ang + bend * math.acos(max(-1, min(1, c)))
    k = np.array(a) + l1 * np.array([math.cos(t), math.sin(t)]); return k

def _outfit(layer, style, P, S, sh_y, hip_y, f, cols, olw, accent=None):
    if style == 'uniform':
        cv2.line(layer, tuple(np.int32(P(0, sh_y + 0.02))), tuple(np.int32(P(0, hip_y + 0.05))), tuple(int(v * 0.55) for v in cols), max(2, int(olw * 0.6)), AA)
        for yy in (sh_y - 0.06, sh_y - 0.16, sh_y - 0.26):
            cv2.circle(layer, tuple(np.int32(P(0.03, yy))), max(2, int(0.012 * S)), hx('e8d27a'), -1, AA)
        cv2.polylines(layer, [np.array([P(-0.06, sh_y + 0.04), P(0, sh_y - 0.05), P(0.06, sh_y + 0.04)], np.float32).astype(np.int32)], False, hx('f0f0f0'), max(2, int(olw * 0.8)), AA)
    elif style == 'hoodie':
        hood = _c(accent) if accent is not None else tuple(int(v * 0.8) for v in cols)
        hc_ = P(0, sh_y + 0.1)
        for pad, c in ((olw, OL), (0, hood)):
            cv2.ellipse(layer, tuple(np.int32(hc_)), (int(0.2 * S + pad), int(0.12 * S + pad)), 0, 0, 360, c, -1, AA)
        pts = np.array([P(-0.1, hip_y + 0.1), P(0, hip_y + 0.04), P(0.1, hip_y + 0.1)], np.float32)
        cv2.polylines(layer, [np.round(pts * 8).astype(np.int32)], False, tuple(int(v * 0.6) for v in cols), max(2, int(olw * 0.7)), AA, 3)
        for sg in (-1, 1): cv2.line(layer, tuple(np.int32(P(sg * 0.035, sh_y + 0.01))), tuple(np.int32(P(sg * 0.04, sh_y - 0.1))), hx('f0f0f0'), max(2, int(olw * 0.5)), AA)
    elif style == 'apron':
        poly = np.array([P(-0.08, sh_y - 0.02), P(0.08, sh_y - 0.02), P(0.13, hip_y - 0.06), P(-0.13, hip_y - 0.06)], np.float32)
        cv2.fillPoly(layer, [np.round(poly * 8).astype(np.int32)], OL, AA, 3)
        cv2.fillPoly(layer, [np.round((poly + (poly.mean(0) - poly) * 0.07) * 8).astype(np.int32)], hx('f4f1e8'), AA, 3)
    elif style == 'coat':
        poly = np.array([P(-0.13, sh_y - 0.02), P(0.13, sh_y - 0.02), P(0.19, 0.20), P(-0.19, 0.20)], np.float32)
        dark = tuple(int(v * 0.7) for v in cols)
        cv2.fillPoly(layer, [np.round(poly * 8).astype(np.int32)], OL, AA, 3)
        inner = poly + (np.mean(poly, 0) - poly) * 0.06
        cv2.fillPoly(layer, [np.round(inner * 8).astype(np.int32)], dark, AA, 3)
        cv2.line(layer, tuple(np.int32(P(0, sh_y - 0.02))), tuple(np.int32(P(0, 0.20))), OL, max(2, int(olw * 0.7)), AA)

def _weapon(layer, spec, info, S, olw, f):
    spec = {'kind': 'sword'} if spec in (True, 'sword', 'blade') else dict(spec)
    hand, el = info; d = hand - el; d = d / (np.linalg.norm(d) + 1e-6)
    ang = math.radians(spec.get('angle', 0)); c, s_ = math.cos(ang), math.sin(ang)
    d = np.array([d[0] * c - d[1] * s_, d[0] * s_ + d[1] * c]); nrm = np.array([-d[1], d[0]])
    L = spec.get('len', 0.55) * S; wd = 0.022 * S; col = _c(spec.get('col', 'd8dde8'))
    base = hand + d * 0.02 * S; tip = hand + d * L
    for pad, cc in ((olw * 0.8, OL), (0, col)):
        poly = np.array([base + nrm * (wd + pad), tip - d * 0.03 * S + nrm * (wd * 0.4 + pad), tip + d * pad, tip - d * 0.03 * S - nrm * (wd * 0.4 + pad), base - nrm * (wd + pad)])
        cv2.fillPoly(layer, [np.round(poly * 8).astype(np.int32)], cc, AA, 3)
    cv2.line(layer, tuple(np.int32(hand - nrm * 0.05 * S)), tuple(np.int32(hand + nrm * 0.05 * S)), OL, max(3, int(olw * 1.2)), AA)
    cv2.line(layer, tuple(np.int32(hand - d * 0.02 * S)), tuple(np.int32(hand - d * 0.1 * S)), _c(spec.get('grip', '3a2a22')), max(3, int(olw * 1.1)), AA)

def _spiky(layer, hc, hr_x, hr_y, S, col, sway, f, olw, n=9):
    """Tufted hair: n triangular spikes along the top arc, thick outline, tips lag with `sway` (inertia)."""
    pts = []; ang = np.linspace(math.pi * 0.93, math.pi * 0.07, n)
    sx, sy = sway[0] * f, sway[1]
    for i, a in enumerate(ang):
        L = (0.34 + 0.26 * (((i * 5) % 7) / 6.0)) * hr_y * (1.0 + 0.25 * math.sin(a))
        rad = np.array([math.cos(a) * hr_x, -math.sin(a) * hr_y]); nrm = rad / (np.linalg.norm(rad) + 1e-6)
        up = np.array([0.0, -1.0]); d = nrm * 0.75 + up * 0.55; d /= np.linalg.norm(d)
        base = np.array([hc[0], hc[1]]) + rad * 0.97; dl = 0.13
        bl = np.array([hc[0] + math.cos(a + dl) * hr_x * 0.97, hc[1] - math.sin(a + dl) * hr_y * 0.97])
        br = np.array([hc[0] + math.cos(a - dl) * hr_x * 0.97, hc[1] - math.sin(a - dl) * hr_y * 0.97])
        tip = base + d * L + np.array([sx * S * 0.13, sy * S * 0.06]) * (L / hr_y)
        pts += [bl, tip, br]
    inner = [(hc[0] + math.cos(a) * hr_x * 0.9, hc[1] - hr_y * 0.62 - math.sin(a) * hr_y * 0.22) for a in np.linspace(0.1, math.pi - 0.1, 8)]
    poly = np.array(pts + inner[::-1], np.float32)
    P8 = np.round(poly * 8).astype(np.int32)
    cv2.fillPoly(layer, [P8], col, AA, 3)
    cv2.polylines(layer, [P8], True, OUTLINE, max(2, int(olw * 1.3)) , AA, 3)

def hand_px(cam, pos, h, hl, flip=False):
    """Screen position of a hand given its local coords (same space as draw_char hands=)."""
    sx, sy, z = cam.proj(np.array(pos, float)); S = cam.f / z * h / 1.32; f = -1 if flip else 1
    return sx + f * hl[0] * S, sy - hl[1] * S

def draw_char(fr, cam, pos, h=1.75, shirt='c9533a', pants='23232b', hair=None, hat=None, glasses=False, mustache=None,
              facing=0.0, arms=((0.15, 0.9), (-0.15, 0.9)), hands=None, legs=0.0, tilt=0.0, lean=0.0, sit=False, flip=False,
              mouth=0.0, brow=0.0, look=(0.0, 0.0), lights_dir=(-0.6, -0.8), lcol=(255, 240, 215), rim=(0, 0), rimcol=(255, 220, 160),
              shade=0.45, tint=(1, 1, 1), shadow=True, blink=0.0, tie=None, cheek=0.0,
              hair_col=None, eye_col=None, eye_glow=0.0, outfit_style='casual', weapon=None, aura_col=None, aura_pulse=1.0, hit_tint=None, skin=None, boots='15151a', hair_style='short', accent=None, sway=(0.0, 0.0), squash=0.0, bulk=1.0):
    skin_c = _c(skin) if skin is not None else SKIN; boot_c = _c(boots); bk = bulk
    sx, sy, z = cam.proj(np.array(pos, float))
    if z < 0.4: return
    ppm = cam.f / z; S = ppm * h / 1.32        # pixels per unit-height scale
    pad = int(1.4 * S) + 20
    # local canvas supersampled by 1 (coordinates *8 internally for AA)
    cw, ch = int(1.0 * S) + 2 * pad, int(2.4 * S) + 2 * pad
    ox, oy = cw / 2, ch - pad                          # feet anchor
    layer = np.zeros((ch, cw, 3), np.uint8); m = np.zeros((ch, cw), np.uint8)
    cols = hx(shirt); pc = hx(pants)
    olw = max(2.0, 0.028 * S)
    f = -1 if flip else 1
    def P(x, y): return (ox + f * x * S, oy - y * S)            # x right, y up (in units of 1.75m=1.0*... S)
    body_h = 0.42 if not sit else 0.38
    hip_y = 0.46 if not sit else 0.28
    sh_y = hip_y + body_h
    lx = lean * 0.5
    hip = (0.0, hip_y); sho = (lx * 0.6, sh_y)
    # legs
    if sit:
        for sgn in (-1, 1):
            hp = np.array(P(sgn * 0.06, hip_y)); knee = np.array(P(sgn * 0.06 + f * 0.22, hip_y + 0.02)); ft = np.array(P(sgn * 0.06 + f * 0.24, 0.02))
            _limb(layer, hp, knee, 0.045 * S, 0.035 * S, pc, olw); _limb(layer, knee, ft, 0.035 * S, 0.03 * S, pc, olw)
            cv2.ellipse(layer, tuple(np.round(ft + [f * 4, 0]).astype(int)), (int(0.06 * S), int(0.028 * S)), 0, 0, 360, boot_c, -1, AA)
    else:
        for sgn in (-1, 1):
            sp = legs * sgn
            hp = np.array(P(sgn * 0.05, hip_y)); ft = np.array(P(sgn * 0.05 + sp * 0.18, 0.015 + (0.06 * max(0, -sp) if legs else 0)))
            kn = _ik(hp, ft, 0.26 * S, 0.25 * S, -f * 1)
            _limb(layer, hp, kn, 0.042 * S * bk, 0.032 * S * bk, pc, olw); _limb(layer, kn, ft, 0.032 * S * bk, 0.028 * S * bk, pc, olw)
            cv2.ellipse(layer, tuple(np.round(ft + [f * 0.04 * S, 0]).astype(int)), (int(0.065 * S), int(0.03 * S)), 0, 0, 360, boot_c, -1, AA)
    # arms behind body (second arm) first
    hand_info = {}
    def arm(i, back):
        ang, ext = arms[i]
        base_x = (-0.11 if i == 0 else 0.11); sp_ = P(base_x + lx * 0.6, sh_y - 0.03)
        if hands is not None and hands[i] is not None:
            hand = np.array(P(*hands[i]))
        else:
            hand = np.array([sp_[0] + f * math.sin(ang * math.pi) * ext * 0.36 * S, sp_[1] + math.cos(ang * math.pi) * ext * 0.36 * S])
        el = _ik(np.array(sp_), hand, 0.19 * S, 0.19 * S, f * (1 if i == 0 else -1))
        c = tuple(int(v * 0.88) for v in cols) if back else cols
        _limb(layer, sp_, el, 0.034 * S * bk, 0.028 * S * bk, c, olw); _limb(layer, el, hand, 0.028 * S * bk, 0.022 * S * bk, skin_c, olw)
        cv2.circle(layer, tuple(np.round(hand).astype(int)), int(0.036 * S), skin_c, -1, AA)
        hand_info[i] = (hand, el)
    arm(1, True)
    # torso pill
    tc = np.array(P(lx * 0.3, (hip_y + sh_y) / 2 + 0.01)); tw = 0.13 * S * bk; th = (body_h / 2 + 0.07) * S
    ang_t = math.degrees(math.atan2(lx * 0.6 * S, body_h * S)) * f
    for pad_, c in ((olw, OL), (0, cols)):
        cv2.ellipse(layer, tuple(np.round(tc).astype(int)), (int(tw + pad_), int(th + pad_)), -ang_t, 0, 360, c, -1, AA)
    if tie: cv2.polylines(layer, [np.array([P(0, sh_y + 0.03), P(0.015, sh_y - 0.12), P(0, sh_y - 0.17), P(-0.015, sh_y - 0.12)], np.float32).astype(np.int32)], True, hx(tie), 2, AA)
    _outfit(layer, outfit_style, P, S, sh_y, hip_y, f, cols, olw, accent)
    arm(0, False)
    if weapon: _weapon(layer, weapon, hand_info[0], S, olw, f)
    # neck + head
    hr_x, hr_y = 0.15 * S, 0.172 * S
    hc = np.array(P(lx + tilt * 0.12, sh_y + 0.2)); 
    cv2.ellipse(layer, tuple(np.round(hc + [0, hr_y * 0.9]).astype(int)), (int(0.03 * S), int(0.05 * S)), 0, 0, 360, skin_c, -1, AA)
    if hair_style == 'long' and (hair_col is not None or hair):
        hcol = _c(hair_col) if hair_col is not None else hx(hair)
        for pad_, c in ((olw, OL), (0, hcol)):
            cv2.ellipse(layer, tuple(np.round(hc + [0, hr_y * 0.12]).astype(int)), (int(hr_x * 1.12 + pad_), int(hr_y * 1.1 + pad_)), 0, 0, 360, c, -1, AA)
            for sg in (-1, 1):
                swx, swy = sway[0] * S * 0.16 * f, sway[1] * S * 0.05
                lock = np.array([(hc[0] + sg * hr_x * 0.7, hc[1]), (hc[0] + sg * hr_x * 1.22, hc[1] + hr_y * 0.3), (hc[0] + sg * hr_x * 1.18 + swx, hc[1] + hr_y * 2.4 + swy), (hc[0] + sg * hr_x * 0.62 + swx, hc[1] + hr_y * 2.3 + swy)], np.float32)
                if pad_: lock = lock + (lock - lock.mean(0)) * 0.06
                cv2.fillPoly(layer, [np.round(lock * 8).astype(np.int32)], c, AA, 3)
    for pad_, c in ((olw * 1.2, OL), (0, skin_c)):
        cv2.ellipse(layer, tuple(np.round(hc).astype(int)), (int(hr_x + pad_), int(hr_y + pad_)), math.degrees(tilt) * -0.4 * f, 0, 360, c, -1, AA)
    hair_c = _c(hair_col) if hair_col is not None else (hx(hair) if hair else None)
    if hair_c:
        pts = []
        for a in np.linspace(math.pi * 0.95, math.pi * 0.05, 18):
            pts.append((hc[0] + math.cos(a) * hr_x * 1.01, hc[1] - math.sin(a) * hr_y * 1.01))
        for a in np.linspace(0.12, math.pi - 0.12, 10):
            pts.append((hc[0] + math.cos(a) * hr_x * 0.9, hc[1] - hr_y * 0.66 - math.sin(a) * hr_y * 0.2))
        cv2.fillPoly(layer, [np.array(pts, np.int32)], hair_c, AA)
        if hair_style == 'spiky': _spiky(layer, hc, hr_x, hr_y, S, hair_c, sway, f, olw)
    # face
    fx = hc[0] + f * look[0] * hr_x * 0.4; fy = hc[1] + hr_y * 0.12 + look[1] * hr_y * 0.2
    ex = 0.45 * hr_x; er = max(2, int(0.017 * S))
    glow_pts = []
    for sg in (-1, 1):
        ep = (int(fx + sg * ex * 0.82), int(fy))
        if blink > 0.5: cv2.line(layer, (ep[0] - er, ep[1]), (ep[0] + er, ep[1]), OL, max(2, int(olw * 0.7)), AA)
        else:
            ecol = _c(eye_col) if eye_col is not None else (25, 22, 30)
            cv2.circle(layer, ep, int(er * (1.25 if eye_col is not None else 1)), ecol, -1, AA)
            if eye_col is not None: glow_pts.append(ep)
            cv2.circle(layer, (ep[0] - 1, ep[1] - 1), max(1, er // 3), (235, 235, 240), -1, AA)
        by = fy - hr_y * 0.33
        bt = brow * hr_y * 0.18
        # brows: brow>0 angry (inner down), <0 sad (inner up)
        inner = (ep[0] - sg * er * 1.8, by + brow * hr_y * 0.2); outer = (ep[0] + sg * er * 2.0, by - brow * hr_y * 0.2)
        cv2.line(layer, tuple(np.int32(inner)), tuple(np.int32(outer)), hx('3a2a22'), max(2, int(0.014 * S)), AA)
        if glasses:
            cv2.circle(layer, ep, int(er * 3.3), (40, 40, 50), max(2, int(0.01 * S)), AA)
    if glasses: cv2.line(layer, (int(fx - ex * 0.82 + er * 3.3), int(fy)), (int(fx + ex * 0.82 - er * 3.3), int(fy)), (40, 40, 50), 2, AA)
    if cheek > 0:
        for sg in (-1, 1): 
            ov = layer.copy(); cv2.circle(ov, (int(fx + sg * ex * 1.2), int(fy + hr_y * 0.3)), int(er * 2.2), (120, 130, 235), -1, AA)
            layer = cv2.addWeighted(layer, 1 - 0.35 * cheek, ov, 0.35 * cheek, 0)
    my = fy + hr_y * 0.52
    if mouth > 0.05:
        cv2.ellipse(layer, (int(fx), int(my)), (int(hr_x * 0.18), int(hr_y * 0.14 * mouth)), 0, 0, 360, (30, 25, 80), -1, AA)
    else:
        cv2.ellipse(layer, (int(fx), int(my - 1)), (int(hr_x * 0.16), int(hr_y * 0.07)), 0, 20 if mouth > -0.2 else 200, 160 if mouth > -0.2 else 340, (30, 25, 80), max(2, int(0.011 * S)), AA)
    if mustache:
        mc = hx(mustache)
        for sg in (-1, 1):
            cv2.ellipse(layer, (int(fx + sg * hr_x * 0.2), int(my - hr_y * 0.12)), (int(hr_x * 0.24), int(hr_y * 0.08)), sg * 18, 0, 360, mc, -1, AA)
    hc_i = tuple(np.round(hc).astype(int))
    if hat:
        hc2 = hx('7b5a3a') if hat == 'cowboy' else hx('3a3d4a')
        if hat == 'cowboy':
            cv2.ellipse(layer, (hc_i[0], int(hc[1] - hr_y * 0.72)), (int(hr_x * 1.7), int(hr_y * 0.22)), 0, 0, 360, OL, -1, AA)
            cv2.ellipse(layer, (hc_i[0], int(hc[1] - hr_y * 0.72)), (int(hr_x * 1.62), int(hr_y * 0.17)), 0, 0, 360, hc2, -1, AA)
            cv2.ellipse(layer, (hc_i[0], int(hc[1] - hr_y * 1.0)), (int(hr_x * 0.8), int(hr_y * 0.45)), 0, 180, 360, OL, -1, AA)
            cv2.rectangle(layer, (int(hc[0] - hr_x * 0.74), int(hc[1] - hr_y * 1.0)), (int(hc[0] + hr_x * 0.74), int(hc[1] - hr_y * 0.72)), hc2, -1)
            cv2.ellipse(layer, (hc_i[0], int(hc[1] - hr_y * 1.0)), (int(hr_x * 0.74), int(hr_y * 0.4)), 0, 180, 360, hc2, -1, AA)
        elif hat == 'horns':
            for sg in (-1, 1):
                tri = np.array([(hc[0] + sg * hr_x * 0.35, hc[1] - hr_y * 0.85), (hc[0] + sg * hr_x * 0.95, hc[1] - hr_y * 1.55), (hc[0] + sg * hr_x * 0.8, hc[1] - hr_y * 0.55)], np.float32)
                cv2.fillPoly(layer, [np.round(tri * 8).astype(np.int32)], OL, AA, 3)
                tri2 = tri + (tri.mean(0) - tri) * 0.2
                cv2.fillPoly(layer, [np.round(tri2 * 8).astype(np.int32)], hx('e8e2d0'), AA, 3)
        elif hat == 'chef':
            cv2.rectangle(layer, (int(hc[0] - hr_x * 0.8), int(hc[1] - hr_y * 1.05)), (int(hc[0] + hr_x * 0.8), int(hc[1] - hr_y * 0.6)), OL, -1)
            cv2.ellipse(layer, (hc_i[0], int(hc[1] - hr_y * 1.35)), (int(hr_x * 0.95), int(hr_y * 0.55)), 0, 0, 360, OL, -1, AA)
            cv2.rectangle(layer, (int(hc[0] - hr_x * 0.74), int(hc[1] - hr_y * 1.0)), (int(hc[0] + hr_x * 0.74), int(hc[1] - hr_y * 0.64)), hx('f6f3ea'), -1)
            cv2.ellipse(layer, (hc_i[0], int(hc[1] - hr_y * 1.35)), (int(hr_x * 0.88), int(hr_y * 0.48)), 0, 0, 360, hx('f6f3ea'), -1, AA)
        elif hat == 'cap':
            cv2.ellipse(layer, hc_i, (int(hr_x * 1.04), int(hr_y * 1.04)), 0, 180, 360, OL, -1, AA)
            cv2.ellipse(layer, hc_i, (int(hr_x * 0.98), int(hr_y * 0.98)), 0, 180, 360, hx('3d6fb5'), -1, AA)
            cv2.ellipse(layer, (hc_i[0] + int(f * hr_x * 0.6), int(hc[1] - hr_y * 0.15)), (int(hr_x * 0.7), int(hr_y * 0.13)), 0, 0, 360, hx('2b4f88'), -1, AA)
    # mask = any non-zero pixel
    m = (layer.max(-1) > 0).astype(np.uint8) * 255
    m = cv2.GaussianBlur(m, (0, 0), 0.6)
    # ----- lighting on the layer: distance-transform shading + rim
    mb = (m > 128).astype(np.uint8)
    dist = cv2.distanceTransform(mb, cv2.DIST_L2, 3).astype(np.float32)
    edge = np.clip(1 - dist / (0.07 * S), 0, 1)
    ld = np.array(lights_dir, np.float32); ld /= np.linalg.norm(ld) + 1e-6
    off = np.float32([[1, 0, ld[0] * 0.05 * S], [0, 1, ld[1] * 0.05 * S]])
    shifted = cv2.warpAffine(m, off, (cw, ch)).astype(np.float32) / 255
    shadow_side = np.clip((m.astype(np.float32) / 255) - shifted, 0, 1)          # pixels with no neighbor toward the light
    shadow_side = cv2.GaussianBlur(shadow_side, (0, 0), 0.025 * S)
    lit = layer.astype(np.float32)
    lit *= (1 - shade * np.clip(shadow_side * 2.2, 0, 1) * (0.4 + 0.6 * edge))[..., None]
    off2 = np.float32([[1, 0, -ld[0] * 0.05 * S], [0, 1, -ld[1] * 0.05 * S]])
    hl = np.clip((m.astype(np.float32) / 255) - cv2.warpAffine(m, off2, (cw, ch)).astype(np.float32) / 255, 0, 1)
    hl = cv2.GaussianBlur(hl, (0, 0), 0.01 * S)
    lit += hl[..., None] * np.array(lcol, np.float32)[None, None] * 0.16
    if rim != (0, 0):
        rr = np.array(rim, np.float32); rr /= np.linalg.norm(rr) + 1e-6
        o3 = np.float32([[1, 0, -rr[0] * 0.03 * S], [0, 1, -rr[1] * 0.03 * S]])
        rm = np.clip((m.astype(np.float32) / 255) - cv2.warpAffine(m, o3, (cw, ch)).astype(np.float32) / 255, 0, 1)
        rm = cv2.GaussianBlur(rm, (0, 0), 0.012 * S)
        lit += rm[..., None] * np.array(rimcol, np.float32)[None, None] * 0.9
    lit *= np.array(tint, np.float32)[None, None]
    ma = m.astype(np.float32) / 255
    if hit_tint:
        k, hc_ = (hit_tint, (255, 255, 255)) if not isinstance(hit_tint, (tuple, list)) else hit_tint
        lit = lit * (1 - k) + np.array(_c(hc_), np.float32)[None, None] * k
    if glow_pts and eye_glow > 0:
        gl = np.zeros((ch, cw), np.float32)
        for ep in glow_pts: cv2.circle(gl, ep, int(er * 1.6), 1.0, -1, AA)
        gl = cv2.GaussianBlur(gl, (0, 0), er * 1.6) * eye_glow
        ecol_ = np.array(_c(eye_col), np.float32)
        lit = lit + gl[..., None] * ecol_[None, None] * 1.4
        ma = np.maximum(ma, np.clip(gl * 1.5, 0, 1))
    if aura_col is not None:
        dil = cv2.GaussianBlur((m > 128).astype(np.float32), (0, 0), 0.06 * S)
        au = np.clip(dil * 2.2, 0, 1) * (1 - ma) * 0.85 * aura_pulse
        acol = np.array(_c(aura_col), np.float32)
        lit = lit * ma[..., None] + acol[None, None] * (1 - ma[..., None])
        ma = np.maximum(ma, au)
    m = (ma * 255).astype(np.uint8)
    # outline darkness keep
    sprite = np.dstack([np.clip(lit, 0, 255).astype(np.uint8), m])
    # blit at pos
    if abs(squash) > 1e-3:      # squash & stretch about the feet (volume-preserving)
        sy_ = max(0.4, 1 + squash); sx_ = 1 / math.sqrt(sy_)
        sprite = cv2.resize(sprite, (max(2, int(cw * sx_)), max(2, int(ch * sy_))), interpolation=cv2.INTER_LINEAR)
        ox, oy = ox * sprite.shape[1] / cw, oy * sprite.shape[0] / ch; ch, cw = sprite.shape[:2]
    x0 = int(round(sx - ox)); y0 = int(round(sy - oy))
    if shadow:
        sh = np.zeros((H, W), np.float32)
        cv2.ellipse(sh, (int(sx), int(sy)), (int(0.2 * S), int(0.045 * S)), 0, 0, 360, 1.0, -1, AA)
        sh = cv2.GaussianBlur(sh, (0, 0), 0.02 * S + 1)
        fr.img[:] = (fr.img.astype(np.float32) * (1 - 0.45 * sh[..., None])).astype(np.uint8)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + cw), min(H, y0 + ch)
    if xb <= xa or yb <= ya: return
    sp = sprite[ya - y0:yb - y0, xa - x0:xb - x0]; a = sp[..., 3:4].astype(np.float32) / 255
    roi = fr.img[ya:yb, xa:xb].astype(np.float32)
    fr.img[ya:yb, xa:xb] = (roi * (1 - a) + sp[..., :3] * a).astype(np.uint8)
    zr = fr.z[ya:yb, xa:xb]; fr.z[ya:yb, xa:xb] = np.where(a[..., 0] > 0.5, z, zr)
