"""v0.3 demo reel (10 s): z-ordered street, spiky hair + sway, anticipation/hitstop strike, directional themes, summon + safe bounds,
props (sink crack, plates, sponge, cart, slipper), animated CTA.  python3 test_v3.py [grid]"""
import sys, math, numpy as np, cv2
from core import *
from char import draw_char, kf, hand_px
from cast import look
from anim import *
from summon import draw_summon
from props import *
from endcards import cta_frame
import preview, subs

SC = {'street': (0, 1.6), 'strike': (1.6, 3.4), 'domain': (3.4, 5.0), 'summon': (5.0, 6.6), 'kitchen': (6.6, 7.6), 'aisle': (7.6, 8.4), 'cta': (8.4, 10.2)}
HIT = 2.6; DOM = 3.95; SUM = 5.4; DUR = 10.2

def hero_kw(**o): return look('voce', **o)

def street(t):
    fr = Frame(); cam = Cam((0.0, 1.5, 0.0), target=(0.0, 1.45, 30.0), f=1000); q = SceneQueue(fr, cam)
    env = env_street(fr, cam, time='dusk', q=q)
    xf = lambda tau: 1.3 * math.sin(tau * 2.2); x = xf(t); z = 7.0 - 1.2 * t
    sw = sway_from(xf, t, gain=2.2); step = math.sin(t * 11)
    q.char((x, abs(step) * 0.05, z), safe=True, **hero_kw(legs=0.7 * step, squash=0.05 * abs(step) - 0.03, sway=sw, flip=(math.cos(t * 2.2) < 0), arms=((0.2 + 0.2 * step, 1.0), (-0.2 - 0.2 * step, 1.0)), mouth=0.5))
    q.char((-2.4, 0, 14), safe=True, **look('mae', legs=0.3 * math.sin(t * 6)))
    q.flush(); apply_fog(fr, **env['fog'])
    return finish(fr, 7.0, 0.15, t)

def finish(fr, focus=None, dofk=0.2, t=0.0, theme='normal', ti=0.0, fpos=None):
    if focus: dof(fr, focus, dofk)
    img = bloom(fr.img, 205, 20, 0.35); img = grade(img, sat=1.08)
    set_domain_theme(theme); img = apply_theme(img, ti, t, fpos)
    return vignette(img, 0.35)

def strike(t):
    th = hitstop(t, [HIT], 3, 0.25)           # animation time with impact freeze
    shk = decay(t, HIT, 4.0); cr = env_cue(t, HIT, 0.04, 0.12, 0.5, lead=0.1)
    cam = screen_shake(cam_kf(th, [(1.6, Cam((0, 1.45, 2.0), target=(0, 1.2, 14), f=1000)), (2.4, Cam((0, 1.4, 3.4), target=(0, 1.2, 14), f=1050), 'ease')]), t, 0.35 * shk, 17, 0.01 * shk, 3)
    fr = Frame(); q = SceneQueue(fr, cam); env = env_arena(fr, cam, q=q)
    set_domain_theme('crimson_rift'); tl = theme_light(cr)
    q.char((-1.3, 0, 7.0), safe=True, **hero_kw(**strike_pose(th, HIT, 0.4), sway=sway_from(lambda tau: strike_pose(tau, HIT)['lean'] * 2, t, 2.5), aura_col=(60, 60, 255) if cr > 0.05 else None, **tl))
    rv = kf(th, [(2.0, 0.0), (HIT, 0.0), (HIT + 0.12, 1.0, 'snap'), (HIT + 0.6, 0.6)])
    q.char((1.4 + 0.5 * rv, 0, 7.0), safe=True, **look('ren', flip=True, lean=0.5 * rv, squash=impact_squash(t, HIT, 0.16), hit_tint=(max(0, 1 - (t - HIT) * 9), (255, 255, 255)) if 0 <= t - HIT < 0.11 else None, sway=(-0.9 * rv, 0), **tl))
    q.flush(); apply_fog(fr, **env['fog'])
    img = finish(fr, 6.0, 0.2, t, 'crimson_rift', cr, (W * 0.45, H * 0.55))
    if HIT <= t < HIT + 0.6:
        k = (t - HIT) * 30; img = slash_arc(img, (160, 1150), (900, 760), (40, 40, 255), 32, 0.3, seg(k, 0, 6)); img = hit_flash(img, (k, 5), (255, 245, 235), 0.38)
    return img

def domain(t):
    di = env_cue(t, DOM, 0.7, 0.9, 0.8, lead=0.35)      # light starts 0.35 s BEFORE the audio cue
    cam = screen_shake(cam_kf(t, [(3.4, Cam((0, 1.4, 0.2), target=(0, 1.0, 6), f=1000)), (4.6, Cam((0, 1.4, 1.2), target=(0, 1.1, 6), f=1000), 'out')]), t, 0.03 * di, 15, 0.004 * di, 2)
    fr = Frame(); fr.img[:] = 20; LS = [Light((0, 2.6, 3), (1, 0.95, 0.8), 0.6, 4.0)]; amb = (0.5, 0.52, 0.6)
    X0, X1, Y1, Z1 = -3.0, 3.0, 2.9, 6.4; zn = cam.pos[2] + 0.4
    for P, tx, rp in (([(X0, Y1, Z1), (X1, Y1, Z1), (X1, 0, Z1), (X0, 0, Z1)], tex_bricks(hx('4f8a4a')), (2, 1)), ([(X0, Y1, zn), (X0, Y1, Z1), (X0, 0, Z1), (X0, 0, zn)], tex_bricks(hx('4f8a4a')), (2, 1)),
                      ([(X1, Y1, Z1), (X1, Y1, zn), (X1, 0, zn), (X1, 0, Z1)], tex_bricks(hx('4f8a4a')), (2, 1)), ([(X0, 0, Z1), (X1, 0, Z1), (X1, 0, zn), (X0, 0, zn)], tex_planks(hx('a87040')), (2, 3))):
        quad(fr, cam, P, tx, rp, LS, amb)
    q = SceneQueue(fr, cam); set_domain_theme('void_glow'); tl = theme_light(di)
    q.char((0.0, 0, 3.4), safe=True, **hero_kw(brow=0.8, mouth=0.1, lean=0.1 * di, legs=0.3, hands=((0.05, 0.7), (-0.05, 0.7)), aura_col=(255, 110, 220) if di > 0.05 else None, aura_pulse=di, eye_col=(255, 140, 240) if di > 0.3 else None, eye_glow=di, **tl))
    q.char((1.5, 0, 4.4), safe=True, **look('padeiro', brow=-0.5 * di, mouth=0.6 * di, **tl))
    q.flush(); fp = cam.proj(np.array([0, 1.2, 3.4]))[:2]
    return finish(fr, 3.4, 0.2, t, 'void_glow', di, fp)

def summon(t):
    fr = Frame(); cam = Cam((0, 1.5, 0), target=(0, 1.3, 30), f=1000); q = SceneQueue(fr, cam); env = env_street(fr, cam, time='day', q=q)
    q.char((-0.9, 0, 4.2), safe=True, **hero_kw(hands=((0.05, 0.9), (-0.05, 0.9)), legs=0.3, brow=0.6, mouth=0.1))
    ap = seg(t, SUM, SUM + 0.7)
    q.custom((2.6, 0, 7.5), lambda: draw_summon(fr, cam, (3.4, 0, 6.0), 2.9, None, t, ap))           # fallback colossus, deliberately near the right edge -> safe bounds pull it in
    q.custom((-1.6, 0, 9.5), lambda: draw_summon(fr, cam, (-3.0, 0, 9.0), 2.0, 'assets/creature.png', t, ap, (120, 220, 255)))   # real RGBA PNG
    q.flush(); apply_fog(fr, **env['fog'])
    img = finish(fr, 5.0, 0.15, t)
    return hit_flash(img, ((t - SUM) * 30, 4), (255, 255, 255), 0.6) if SUM <= t < SUM + 0.3 else img

def kitchen(t):
    cam = Cam((0, 1.5, 0.7), target=(0, 0.9, 6), f=1000); fr = Frame(); fr.img[:] = 20; LS = [Light((0, 2.5, 3), (1, 0.95, 0.8), 0.5, 4.5)]; amb = (0.55, 0.58, 0.66)
    X0, X1, Y1, Z1 = -3.0, 3.0, 2.9, 6.4; zn = cam.pos[2] + 0.4
    quad(fr, cam, [(X0, Y1, Z1), (X1, Y1, Z1), (X1, 0, Z1), (X0, 0, Z1)], tex_plain(hx('f0d060'), cells=3), (2, 1), LS, amb)
    quad(fr, cam, [(X0, 0, Z1), (X1, 0, Z1), (X1, 0, zn), (X0, 0, zn)], tex_checker(hx('f4f1e8'), hx('b04a3a'), 10, 512), (4, 5), LS, amb)
    q = SceneQueue(fr, cam); cr = seg(t, 6.9, 7.3); sp = ease(seg(t, 7.1, 7.5))
    info = kitchen_sink(q, (0, 0, 2.6), LS, amb, split=sp)
    hp = (0.15, 0.95)
    q.char((0, 0, 3.6), **hero_kw(hands=(hp, (-0.1, 0.8)), brow=0.5, mouth=0.1, legs=0.2))
    def dishes():
        for i, (dx, dz) in enumerate(((-0.25, 0.0), (0.0, 0.08), (0.22, -0.02))): plate(fr.img, cam, (dx, 0.74 + 0.03 * i, 2.6 + dz), 0.14, clean=0.0 if t < 7.3 else 1.0, t=t)
    q.custom((0, 0.7, 2.55), dishes); q.flush()
    crack_decal(fr.img, cam, [(-0.4, 0.95, 2.19), (0.4, 0.95, 2.19), (0.4, 0.0, 2.19), (-0.4, 0.0, 2.19)], cr)
    sponge(fr.img, hand_px(cam, (0, 0, 3.6), 1.75, hp), -20, 0.9)
    return finish(fr, 3.2, 0.2, t)

def aisle(t):
    cam = Cam((0, 1.45, 0.0), target=(0, 0.9, 8), f=1000); fr = Frame(); fr.img[:] = 20; LS = [Light((0, 2.8, 4), (1, 1, 0.95), 0.8, 8)]; amb = (0.6, 0.62, 0.68)
    quad(fr, cam, [(-2.7, 3, 12), (2.7, 3, 12), (2.7, 0, 12), (-2.7, 0, 12)], tex_plain(hx('d8e0e8')), (2, 1), LS, amb)
    quad(fr, cam, [(-2.7, 0, 12), (2.7, 0, 12), (2.7, 0, 0.4), (-2.7, 0, 0.4)], tex_checker(hx('d8d4c8'), hx('9aa0a8'), 8, 512), (3, 8), LS, amb)
    q = SceneQueue(fr, cam); shopping_cart(q, (0.5, 0, 3.4), yaw=-0.5, LS=LS, amb=amb)
    m = look('mae', arms=((0.1, 0.9), (-0.1, 0.9)), brow=0.55, mouth=-0.5, hands=((-0.28, 0.9), (0.2, 0.45)), sway=(0.3 * math.sin(t * 5), 0))
    q.char((-0.9, 0, 3.6), **m); q.flush()
    slipper(fr.img, hand_px(cam, (-0.9, 0, 3.6), 1.75, (-0.28, 0.9)), 70 + 8 * math.sin(t * 9), 1.1)
    return finish(fr, 3.5, 0.15, t)

def render_frame(f):
    t = f / 30.0
    for name, fn in (('street', street), ('strike', strike), ('domain', domain), ('summon', summon), ('kitchen', kitchen), ('aisle', aisle)):
        if SC[name][0] <= t < SC[name][1]: return fn(t)
    return cta_frame(t - SC['cta'][0], 1.8)

if __name__ == '__main__':
    ts = preview.auto_times({k: v for k, v in SC.items() if k != 'cta'}, fx_peaks=(HIT, DOM, SUM), dur=DUR) + [8.4 + 0.3, 8.4 + 1.0, 8.4 + 1.6]
    preview.grid(render_frame, sorted(set(ts)), 'v3_preview.jpg', cols=6)
