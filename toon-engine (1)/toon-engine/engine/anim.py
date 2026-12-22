"""toon anim: layered-animation helpers that are pure functions of t (safe for parallel frame rendering)."""
import math, numpy as np
from core import lerp, ease, seg, clamp, back_out

def anticipate(t, t0, dur=0.35, back=0.18, over=0.12):
    """0 -> dips to -back (anticipation) -> overshoots to 1+over -> settles at 1 (follow-through). t0 = start of the move."""
    u = (t - t0) / dur
    if u <= 0: return 0.0
    if u < 0.3: return -back * ease(u / 0.3)
    if u < 0.6: return lerp(-back, 1 + over, ease((u - 0.3) / 0.3))
    if u < 1.0: return lerp(1 + over, 1.0, ease((u - 0.6) / 0.4))
    return 1.0

def spring(fn, t, k=180.0, c=14.0, window=1.2, dt=1 / 120):
    """Value of a damped spring chasing fn(t), integrated from t-window (so it is stateless/deterministic). Lags and overshoots fn."""
    tau = t - window; x = fn(tau); v = 0.0
    while tau < t:
        a = k * (fn(tau) - x) - c * v; v += a * dt; x += v * dt; tau += dt
    return x

def sway_from(fn_x, t, gain=1.6, k=120.0, c=9.0, fn_y=None):
    """Secondary motion for hair/cloth: (sx, sy) in -1..1 from how far a spring lags behind the driving value (e.g. world x)."""
    sx = clamp(gain * (spring(fn_x, t, k, c) - fn_x(t)), -1, 1)
    sy = clamp(gain * (spring(fn_y, t, k, c) - fn_y(t)), -1, 1) if fn_y else 0.0
    return (sx, sy)

def impact_squash(t, t0, amt=-0.22, dur=0.28):
    """Squash on landing/impact then wobble back: amt<0 squash (wide), >0 stretch."""
    u = (t - t0) / dur
    return 0.0 if u < 0 or u > 1.6 else amt * math.exp(-3.2 * u) * math.cos(7.0 * u)

def hitstop(t, hits, frames=3, catchup=0.25, fps=30):
    """Time-warp for impact freeze: animation time holds `frames` frames at each hit, then catches up smoothly (no permanent drift,
    audio stays in sync). Feed the returned time to your animation (not to subtitles/audio)."""
    d = frames / fps
    for h in sorted(hits):
        if h <= t < h + d: return h
        if h + d <= t < h + d + catchup: t = h + (t - h - d) * (1 + d / catchup)
    return t

def env_cue(t, t0, attack=0.3, hold=0.2, release=0.5, lead=0.0):
    """0..1 intensity envelope for lights/themes. lead>0 starts the ramp BEFORE the cue so light arrives with the sound."""
    a0 = t0 - lead
    if t < a0: return 0.0
    if t < a0 + attack: return ease((t - a0) / attack)
    if t < a0 + attack + hold: return 1.0
    return 1.0 - ease((t - a0 - attack - hold) / release)

def decay(t, t0, rate=3.0): return math.exp(-rate * (t - t0)) if t >= t0 else 0.0

def strike_pose(t, t_hit, windup=0.35, follow=0.4, side=1):
    """Generic overhead/forward strike as draw_char kwargs: wind-up (arm back, lean back, crouch) -> snap forward at t_hit -> follow-through settle."""
    p = anticipate(t, t_hit - windup * 0.9, windup, back=0.25, over=0.15)
    ang = lerp(0.1, 0.95, clamp(-p * 3.5)) if p < 0 else lerp(0.95, 0.05, clamp(p)) + 0.06 * max(0, p - 1) * 6
    lean = 0.12 * p if p > 0 else -0.18 * (-p / 0.25)
    sq = impact_squash(t, t_hit, -0.14) + (0.08 if -0.2 < t - t_hit < 0 else 0)
    return dict(arms=((0.12, 0.9), (-ang * side if side else -ang, 1.05)), lean=lean, squash=sq, legs=0.35 + 0.15 * clamp(p), tilt=-0.1 * p)
