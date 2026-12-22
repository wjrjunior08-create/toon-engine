# toon-engine

Procedural 2D animation framework in Python for automated vertical short-form video rendering (`1080×1920`, `30 fps`) using **Python** and **FFmpeg** — no manual 3D modeling or heavy keyframing required.

## Features
- Procedural frame-by-frame 2D rendering in Python
- Synchronized subtitles (`subs.py`) and audio/music mixing (`audio.py`)
- Automated QA contact sheet generation before final mux
- Designed to run locally on modest hardware (Windows/Linux)

## Requirements
- Python 3.10+ (tested on Python 3.15.3)
- FFmpeg in system `PATH`

## Quick Start
```bash
pip install -r requirements.txt
python render.py
