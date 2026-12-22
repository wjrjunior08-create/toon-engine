import sys, numpy as np, cv2
from core import *
from char import draw_char

def office(t=0.0, out='office.jpg'):
    fr = Frame(); fr.img[:] = 20
    cam = Cam((0.3 + 0.1*math.sin(t), 1.35, 0.3), target=(0.1, 1.0, 6.0), f=1000)
    X0, X1, Y1, Z1 = -3.2, 3.2, 2.9, 6.5
    lamp = Light((0.0, 2.9, 3.0), (0.75, 0.95, 1.0), 0.55, 3.5)
    win = Light((-3.0, 2.0, 3.5), (1.0, 0.85, 0.5), 1.4, 3.0, spot=(1, -0.5, 0.1), cone=(0.4, 0.9))
    LS = [lamp, win]; amb = (0.42, 0.50, 0.50)
    brick = tex_bricks(hx('4f8a4a')[::1], rows=14, cols=7)
    quad(fr, cam, [(X0, Y1, Z1), (X1, Y1, Z1), (X1, 0, Z1), (X0, 0, Z1)], brick, (2, 1), LS, amb)
    quad(fr, cam, [(X0, Y1, 0), (X0, Y1, Z1), (X0, 0, Z1), (X0, 0, 0)], brick, (2, 1), LS, amb)
    quad(fr, cam, [(X1, Y1, Z1), (X1, Y1, 0), (X1, 0, 0), (X1, 0, Z1)], brick, (2, 1), LS, amb)
    quad(fr, cam, [(X0, Y1, 0), (X1, Y1, 0), (X1, Y1, Z1), (X0, Y1, Z1)], tex_plain(hx('d9d2b4'), cells=3), (1, 1), LS, amb)
    quad(fr, cam, [(X0, 0, Z1), (X1, 0, Z1), (X1, 0, 0), (X0, 0, 0)], tex_carpet(hx('3a5a96')), (3, 3), LS, (0.55, 0.55, 0.6))
    # baseboard
    quad(fr, cam, [(X0, 0.18, Z1 - .01), (X1, 0.18, Z1 - .01), (X1, 0, Z1 - .01), (X0, 0, Z1 - .01)], tex_plain(hx('d8d0b8')), (1, 1), LS, amb, outline=OUTLINE, olw=2)
    # window on left wall
    wp = [(X0 + .02, 2.6, 2.2), (X0 + .02, 2.6, 4.2), (X0 + .02, 1.0, 4.2), (X0 + .02, 1.0, 2.2)]
    quad(fr, cam, wp, tex_plain(hx('ffe9a8'), cells=2, var=0.03), (1, 1), (), (1, 1, 1), outline=hx('3b2a1c'), olw=7, emissive=1.0)
    for z in (3.2,):
        cv2.line(fr.img, tuple(np.int32(cam.proj(np.array([X0 + .03, 2.6, z]))[:2])), tuple(np.int32(cam.proj(np.array([X0 + .03, 1.0, z]))[:2])), hx('3b2a1c'), 6, AA)
    cv2.line(fr.img, tuple(np.int32(cam.proj(np.array([X0 + .03, 1.8, 2.2]))[:2])), tuple(np.int32(cam.proj(np.array([X0 + .03, 1.8, 4.2]))[:2])), hx('3b2a1c'), 6, AA)
    # wall clock (back wall)
    cx, cy, _ = cam.proj(np.array([0.9, 2.1, Z1 - .02])); rr = cam.f * 0.32 / (Z1 - cam.pos[2])
    cv2.circle(fr.img, (int(cx), int(cy)), int(rr * 1.12), OUTLINE, -1, AA); cv2.circle(fr.img, (int(cx), int(cy)), int(rr), hx('f3ecd8'), -1, AA)
    for k in range(12):
        a = k * math.pi / 6; cv2.line(fr.img, (int(cx + math.sin(a) * rr * .82), int(cy - math.cos(a) * rr * .82)), (int(cx + math.sin(a) * rr * .93), int(cy - math.cos(a) * rr * .93)), (40, 40, 50), 3, AA)
    cv2.line(fr.img, (int(cx), int(cy)), (int(cx + rr * .5 * math.sin(2.4)), int(cy - rr * .5 * math.cos(2.4))), (40, 40, 50), 7, AA)
    cv2.line(fr.img, (int(cx), int(cy)), (int(cx + rr * .78 * math.sin(0.3)), int(cy - rr * .78 * math.cos(0.3))), (40, 40, 50), 5, AA)
    # door
    quad(fr, cam, [(1.7, 2.3, Z1 - .02), (2.7, 2.3, Z1 - .02), (2.7, 0, Z1 - .02), (1.7, 0, Z1 - .02)], tex_planks(hx('7a4a2a'), rows=6, vertical=True), (1, 1), LS, amb, outline=OUTLINE, olw=5)
    box(fr, cam, (-0.5, 0, 4.9), (0.55, 0.45, 0.5), tex_plain(hx('4a4a58')), lights=LS, amb=amb, olw=3)
    draw_char(fr, cam, (-0.5, 0, 4.9), h=1.7, shirt='c9533a', hair='3a2a22', mustache='4a2f20', sit=True, mouth=0.1, brow=0.2, lights_dir=(-0.7, -0.5), rim=(0.7, 0.6), hands=((0.12, 0.6), (-0.1, 0.55)))
    # desk (box)
    wood = tex_planks(hx('9a6a3a'), rows=5)
    box(fr, cam, (-0.5, 0, 4.2), (2.0, 0.75, 0.9), wood, wood, lights=LS, amb=amb, olw=5)
    # papers/laptop on desk
    box(fr, cam, (-0.1, 0.75, 4.1), (0.55, 0.03, 0.4), tex_plain(hx('eeeeee')), lights=LS, amb=amb, olw=2)
    box(fr, cam, (-0.95, 0.75, 4.2), (0.3, 0.02, 0.22), tex_plain(hx('dcd5c0')), lights=LS, amb=amb, olw=2)
    # chair + characters
    draw_char(fr, cam, (1.05, 0, 2.7), h=1.78, shirt='3a6fb0', hair='222222', glasses=True, lean=0.15, mouth=0.5, brow=-0.3, flip=True, arms=((0.7, 0.9), (0.25, 0.8)), lights_dir=(-0.7, -0.5), rim=(0.7, 0.6))
    # window light shaft on floor/wall
    light_patch(fr.img, cam, [(X0, 2.6, 2.2), (X0, 2.6, 4.2), (0.8, 0.0, 5.0), (-0.6, 0.0, 1.2)], hx('7ad8ff')[::-1], 0.30, 28, grad=(1.0, 0.1))
    light_patch(fr.img, cam, [(-3.1, 2.55, 2.4), (-3.1, 2.55, 4.0), (-2.2, 0.9, 4.8), (-2.2, 0.9, 2.6)], (60, 190, 255), 0.35, 22, grad=(1.0, 0.2))
    glow_spot(fr.img, *cam.proj(np.array([0.0, 2.9, 3.0]))[:2], 220, (150, 200, 255), 0.18)
    dof(fr, 3.2, 0.35)
    img = bloom(fr.img, 190, 22, 0.55); img = grade(img, (0.0, 0.0, 0.0), (1.03, 1.0, 0.98), 1.12, 1.07); img = vignette(img, 0.45)
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
if __name__ == '__main__': office()
