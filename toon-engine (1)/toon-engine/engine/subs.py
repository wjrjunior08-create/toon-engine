"""toon subs: small bold white captions with black outline, lower-middle area. Reads words.json or .srt."""
import json, re, os, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
W, H = 1080, 1920
FONT = '/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'

def _t2s(t):
    h, m, s = t.replace(',', '.').split(':'); return int(h) * 3600 + int(m) * 60 + float(s)

def load_srt(path):
    out = []
    for blk in re.split(r'\n\s*\n', open(path, encoding='utf-8').read().strip()):
        ln = blk.strip().splitlines()
        m = next((re.match(r'(\S+)\s*-->\s*(\S+)', l) for l in ln if '-->' in l), None)
        if m: out.append([_t2s(m.group(1)), _t2s(m.group(2)), ' '.join(l for l in ln if '-->' not in l and not l.strip().isdigit()).strip()])
    return out

def load_words(path):
    """Accepts [{word,start,end}], {'words':[...]}, whisper {'segments':[{'words':[...]}]} (keys text/word, start/end)."""
    d = json.load(open(path, encoding='utf-8'))
    if isinstance(d, dict): d = d['words'] if 'words' in d else [w for s in d['segments'] for w in s['words']]
    return [(float(w['start']), float(w['end']), (w.get('word') or w.get('text')).strip()) for w in d]

def group_words(words, max_words=4, max_dur=1.8, gap=0.35):
    out, cur = [], []
    for w in words:
        if cur and (len(cur) >= max_words or w[1] - cur[0][0] > max_dur or w[0] - cur[-1][1] > gap or cur[-1][2][-1:] in '.!?'):
            out.append([cur[0][0], cur[-1][1], ' '.join(x[2] for x in cur)]); cur = []
        cur.append(w)
    if cur: out.append([cur[0][0], cur[-1][1], ' '.join(x[2] for x in cur)])
    return out

class Subs:
    def __init__(s, path, **kw):
        s.chunks = load_srt(path) if path.lower().endswith('.srt') else group_words(load_words(path), **kw)
    def at(s, t):
        for a, b, txt in s.chunks:
            if a - 0.02 <= t <= b + 0.12: return txt, a
        return None, 0
    def draw(s, img, t, **kw):
        txt, t0 = s.at(t)
        return img if txt is None else draw_caption(img, txt, t - t0, **kw)

_fc = {}
def draw_caption(img, text, age=1.0, size=60, y=0.80, maxw=0.88, stroke=6, col=(255, 255, 255)):
    """img BGR uint8 -> same with caption (pop-in over the first 0.12 s). y = fraction of height of the text centre."""
    sz = int(size * (0.85 + 0.15 * max(0.0, min(1, age / 0.12)) ** 0.5))
    f = _fc.setdefault(sz, ImageFont.truetype(FONT, sz))
    words, lines, cur = text.split(), [], ''
    for w in words:
        tst = (cur + ' ' + w).strip()
        if cur and f.getlength(tst) > W * maxw: lines.append(cur); cur = w
        else: cur = tst
    lines.append(cur)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil)
    lh = int(sz * 1.25); y0 = int(H * y - lh * len(lines) / 2)
    for i, ln in enumerate(lines):
        d.text((W / 2, y0 + i * lh + lh / 2), ln, font=f, fill=(col[2], col[1], col[0]), anchor='mm', stroke_width=stroke, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def text_over(img, txt, y, size, col=(255, 255, 255), stroke=8, scale=1.0, rot=0):
    """Big pop-style title text (Poppins Bold) centred at y with dark outline; scale/rot for pop-in animations."""
    f = ImageFont.truetype(FONT, max(8, int(size * scale))); pil = Image.new('RGBA', (W, 400), (0, 0, 0, 0)); d = ImageDraw.Draw(pil)
    d.text((W / 2, 200), txt, font=f, fill=(col[2], col[1], col[0], 255), anchor='mm', stroke_width=stroke, stroke_fill=(20, 15, 30, 255))
    if rot: pil = pil.rotate(rot, resample=Image.BICUBIC)
    a = np.array(pil); y0 = int(y - 200); out = img.copy(); ya, yb = max(0, y0), min(H, y0 + 400)
    if yb <= ya: return out
    s = a[ya - y0:yb - y0]; al = s[..., 3:4].astype(np.float32) / 255
    out[ya:yb] = (out[ya:yb] * (1 - al) + s[..., [2, 1, 0]] * al).astype(np.uint8); return out
