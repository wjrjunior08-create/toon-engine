"""v0.2 demo: arena + cast + sprite + VFX + domain theme + subs. python3 test_fight.py [still|clip]"""
import sys, os, numpy as np, cv2, json
from core import *
from char import draw_char, kf
from cast import look
import subs, audio

def frame(t, fps=30):
    fr = Frame()
    cam = screen_shake(Cam((0, 1.45, 2.0), target=(0, 1.2, 14.0), f=1000), t, amp=0.06 * max(0, 1 - abs(t - 1.5) * 3), seed=1)
    env = env_arena(fr, cam)
    q = SceneQueue(fr, cam)
    ax = kf(t, [(0, -1.9), (1.2, -1.9), (1.5, -0.6), (2.0, -1.2)])      # attacker lunge
    q.sprite((2.6, 0, 9.5), 'assets/creature.png', 2.0, flip=True)
    q.char((-1.2, 0, 7.0), **look('kairo', lean=0.1, arms=((0.7, 1.0), (0.4, 0.9)), mouth=0.2, brow=0.3, aura_pulse=1.0, flip=False))
    q.char((ax + 3.0, 0, 7.2), **look('ren', flip=True, lean=kf(t, [(0, 0), (1.3, -0.2), (1.5, 0.5)]), arms=((0.55, 1.0), (0.3, 1.0)),
                                        hit_tint=(max(0, 1 - abs(t - 1.5) * 8), (255, 255, 255)) if abs(t - 1.5) < 0.12 else None, mouth=0.6, brow=0.5))
    q.flush()
    dof(fr, 5.5, 0.25); img = fr.img
    if 1.4 < t < 1.9: img = slash_arc(img, (320, 1000), (820, 1300), (60, 60, 255), 24, prog=seg(t, 1.4, 1.65))
    img = bloom(img, 195, 22, 0.5); img = grade(img, sat=1.1)
    if t > 1.5: img = hit_flash(img, ((t - 1.5) * fps, 3), (255, 240, 220), 0.7)
    set_domain_theme('void_glow' if t > 2.2 else 'normal'); img = apply_theme(img, seg(t, 2.2, 2.7), t)
    return vignette(img, 0.35)

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'still'
    if mode == 'still':
        for name, t in (('fight_a', 1.0), ('fight_b', 1.55), ('fight_c', 2.9)):
            im = subs.draw_caption(frame(t), 'Isso é só o começo.', 1.0); cv2.imwrite(name + '.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    else:
        # synthetic voice + bgm to exercise audio.py / lip-sync / subs.json / mux
        sr = 44100; tt = np.arange(int(3.5 * sr)) / sr
        voice = (np.sin(2 * np.pi * 180 * tt) * (np.sin(tt * 9) > 0) * 0.5).astype(np.float32)
        from scipy.io import wavfile; wavfile.write('voice.wav', sr, (voice * 32767).astype(np.int16))
        wavfile.write('bgm.wav', sr, (np.sin(2 * np.pi * 110 * tt) * 0.3 * 32767).astype(np.int16))
        json.dump([{'word': w, 'start': 0.2 + i * 0.5, 'end': 0.6 + i * 0.5} for i, w in enumerate('Isso é só o começo , sério'.split())], open('words.json', 'w'))
        v, mix = audio.build_mix('voice.wav', 'bgm.wav', 'mix.wav')
        env = audio.envelope(v, fps=30); mc = audio.mouth_curve(env); S = subs.Subs('words.json')
        os.makedirs('frames', exist_ok=True)
        for f in range(105):
            t = f / 30; im = S.draw(frame(t), t); cv2.imwrite('frames/f%05d.jpg' % f, im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        audio.mux('frames/f%05d.jpg', 'mix.wav', 'clip.mp4'); print('mouth max', mc.max(), 'frames', len(mc))
