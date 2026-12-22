"""toon audio: voice/bgm loading, automatic ducking, per-frame RMS envelope (lip-sync) and final ffmpeg mux."""
import subprocess, os, tempfile, numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.ndimage import uniform_filter1d

SR = 44100

def to_wav(path, out=None, sr=SR):
    """Any audio file (mp3/m4a/wav) -> mono-or-stereo float32 wav at sr via ffmpeg. Returns wav path."""
    out = out or os.path.join(tempfile.mkdtemp(), 'in.wav')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', path, '-ar', str(sr), '-ac', '2', out], check=True)
    return out

def load(path, sr=SR):
    """-> float32 array (n,2) at sr, peak untouched."""
    if not path.lower().endswith('.wav'): path = to_wav(path, sr=sr)
    r, d = wavfile.read(path)
    d = d.astype(np.float32) / (32768.0 if d.dtype == np.int16 else (2147483648.0 if d.dtype == np.int32 else 1.0))
    if d.ndim == 1: d = np.stack([d, d], 1)
    if r != sr: d = resample_poly(d, sr, r, axis=0).astype(np.float32)
    return d

def envelope(voice, sr=SR, fps=30, n_frames=None, smooth=2):
    """Per-frame RMS of the voice normalised 0..1 (95th percentile = 1)."""
    mono = voice.mean(1); hop = sr / fps
    n = n_frames or int(len(mono) / hop)
    env = np.array([np.sqrt(np.mean(mono[int(i * hop):int((i + 1) * hop) + 1] ** 2) + 1e-12) for i in range(n)], np.float32)
    ref = np.percentile(env[env > 1e-4], 95) if (env > 1e-4).any() else 1.0
    env = np.clip(env / (ref + 1e-9), 0, 1)
    return uniform_filter1d(env, smooth) if smooth > 1 else env

def mouth_curve(env, gate=0.08, gain=1.4):
    """env -> mouth openness 0..1 per frame (0 below gate). Use mouth=curve[f] in draw_char (mouth<0.05 draws a closed smile)."""
    return np.clip((env - gate) * gain, 0, 1)

def duck(bgm, voice, sr=SR, depth_db=-12.0, attack=0.05, release=0.4):
    """Lower bgm under the voice using a smoothed voice-activity envelope."""
    n = min(len(bgm), len(voice)); v = np.abs(voice[:n].mean(1))
    win = int(sr * 0.03); e = uniform_filter1d(v, win); act = np.clip(e / (np.percentile(e, 95) * 0.25 + 1e-9), 0, 1)
    a, r_ = np.exp(-1 / (sr * attack)), np.exp(-1 / (sr * release)); g = np.empty(n, np.float32); cur = 0.0
    step = 64
    for i in range(0, n, step):
        tgt = act[i]; k = a if tgt > cur else r_
        cur = k * cur + (1 - k) * tgt; g[i:i + step] = cur
    gain = 1 - g * (1 - 10 ** (depth_db / 20))
    out = bgm[:n] * gain[:, None]
    return out

def build_mix(voice_path, bgm_path=None, out_wav='mix.wav', depth_db=-12.0, bgm_level=0.5, tail=0.0, sr=SR):
    """voice (+ optional bgm, ducked) -> mix.wav. Returns (voice_array, mix_array)."""
    v = load(voice_path, sr); v = v / (np.abs(v).max() + 1e-9) * 0.9
    n = len(v) + int(tail * sr); vp = np.zeros((n, 2), np.float32); vp[:len(v)] = v
    mix = vp.copy()
    if bgm_path:
        b = load(bgm_path, sr); b = b / (np.abs(b).max() + 1e-9) * bgm_level
        b = np.resize(b, (n, 2)) if len(b) < n else b[:n]
        mix += duck(b, vp, sr, depth_db)
    mix = np.clip(mix / max(1.0, np.abs(mix).max() / 0.95), -1, 1)
    wavfile.write(out_wav, sr, (mix * 32767).astype(np.int16))
    return vp, mix

def mux(frames_pattern, wav, out_mp4, fps=30, crf=20, size='1080x1920'):
    """frames_pattern like 'frames/f%05d.jpg' + mix wav -> mp4 (libx264 + aac, loudnorm -16 LUFS)."""
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', frames_pattern, '-i', wav,
           '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11', '-vf', 'scale=%s' % size.replace('x', ':'), '-c:v', 'libx264', '-preset', 'veryfast', '-crf', str(crf),
           '-pix_fmt', 'yuv420p', '-r', str(fps), '-c:a', 'aac', '-b:a', '192k', '-map', '0:v:0', '-map', '1:a:0', '-shortest', '-movflags', '+faststart', out_mp4]
    subprocess.run(cmd, check=True); return out_mp4
