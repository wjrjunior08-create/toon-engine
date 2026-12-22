"""toon preview: ALWAYS run before the full render. Builds a contact sheet over opening/z-order, each scene, FX peaks and the ending, plus basic QA flags."""
import numpy as np, cv2

def auto_times(scenes, fx_peaks=(), dur=None, opening=0.2):
    """scenes = {'name': (t0, t1)}; returns sorted unique sample times: opening, each scene start+0.15 / middle / end-0.15, every FX peak (+/-), last frame."""
    ts = {opening}
    for n, (a, b) in scenes.items(): ts |= {a + 0.15, (a + b) / 2, b - 0.15}
    for p in fx_peaks: ts |= {p - 0.12, p, p + 0.2}
    if dur: ts.add(dur - 0.1)
    return sorted(round(t, 2) for t in ts if t >= 0 and (dur is None or t < dur))

def qa(img):
    g = img.astype(np.float32).mean(-1); edge = np.concatenate([g[:, :6].ravel(), g[:, -6:].ravel()]); inner = g[:, 60:120]
    return dict(white=float((img.min(-1) >= 250).mean()), black=float((img.max(-1) <= 6).mean()), mean=float(g.mean()), edge_hot=float(np.abs(edge.mean() - inner.mean())))

def flags(m):
    f = []
    if m['white'] > 0.30: f.append('BLOWN-WHITES')
    if m['black'] > 0.60 or m['mean'] < 22: f.append('TOO-DARK')
    return f

def grid(render_frame, times, path='preview.jpg', cols=5, thumb=(324, 576), fps=30):
    """Render render_frame(f) at the given times, save a contact sheet and print per-frame QA. Returns list of (t, metrics, flags)."""
    ims, rep = [], []
    for t in times:
        im = render_frame(int(round(t * fps))); m = qa(im); fl = flags(m); rep.append((t, m, fl))
        th = cv2.resize(im, thumb); cv2.putText(th, '%.2fs %s' % (t, ' '.join(fl)), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255) if not fl else (0, 0, 255), 2, cv2.LINE_AA); ims.append(th)
    while len(ims) % cols: ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(path, np.vstack([np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    for t, m, fl in rep: print('%6.2fs white=%.2f black=%.2f mean=%5.1f %s' % (t, m['white'], m['black'], m['mean'], ' '.join(fl)))
    return rep
