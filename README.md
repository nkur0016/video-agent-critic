# video-agent-critic

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#quick-start)
[![Agent Skills](https://img.shields.io/badge/Agent_Skills-Antigravity_%7C_Claude_Code-7C3AED.svg)](#install-as-agent-skills)

**Machine-vision eyes and acoustic ears for AI video & animation agents.**

Most coding agents generate videos blindly: they render an MP4, check that `ffmpeg` exited with `0`, and declare victory—missing clipped captions, static slides, robotic monotone TTS, dead-air gaps, or `-24 LUFS` loudness mismatches.

`video-agent-critic` packages two deterministic self-inspection skills so multimodal agents (`Antigravity`, `Claude Code`, `Cursor`) actually **see every cut** and **read their own audio** before delivering a render:

| Skill | Output Artifacts | Enforced Gates |
|---|---|---|
| **`visual-self-critic`** | `strip_hook_4fps.jpg`, `sheet_shots.jpg`, `crops_1to1.jpg`, `vs_reference.jpg`, `visual_report.json` | `yuv420p` compatibility, `0–6s` 4fps hook motion, `>2.0s` static-hold detector, ITU photosensitivity flash guard, side-by-side reference parity |
| **`audio-self-reader`** | `audio_dashboard.png` (4-panel), `audio_report.json` | EBU R128 `-14.0 ± 1.2 LUFS`, True Peak `<= -1.0 dBTP`, autocorrelation `F0` pitch variance (`>= 15 Hz` to reject monotone TTS), dead-air `< -42 dB` gap detector, tail cutoff check |

---

## Architecture

```mermaid
flowchart LR
    A["Draft / Final MP4"] --> B["visual-self-critic"]
    A --> C["audio-self-reader"]
    R["Benchmark Reference MP4"] -.-> B
    B --> D["4fps Hook Strip + Shot Sheet + 1:1 Crops + vs_reference.jpg"]
    C --> E["4-Panel Audio Dashboard (Waveform + Spectrogram + RMS + F0 Pitch)"]
    D --> F["Multimodal Agent Reads Artifacts & Fixes Code Before Delivery"]
    E --> F
```

---

## Quick Start

```bash
pip install -r requirements.txt
```

*(Requires `ffmpeg` and `ffprobe` on `PATH`.)*

### 1. Visual Self-Inspection (+ Reference Benchmark Comparison)

```bash
python skills/visual-self-critic/scripts/inspect_visuals.py render.mp4 \
  --ref reference.mp4 \
  --out ./qa_visual
```

Generates:
- `qa_visual/strip_hook_4fps.jpg` — 24 frames across `0.0s–6.0s` to verify scroll-stopping motion from frame 0
- `qa_visual/sheet_shots.jpg` — Midpoint of every detected cut with shot duration labels
- `qa_visual/crops_1to1.jpg` — 1:1 zoomed crops of center hero/faces and lower-third captions to catch overlap or edge clipping
- `qa_visual/vs_reference.jpg` — 8-column top-vs-bottom visual comparison against the reference video
- `qa_visual/visual_report.json` — Cut timestamps, shot durations, colorfulness, luma, and `PASS` / `FAIL` verdict

### 2. Acoustic & Voice Expressiveness Self-Reading

```bash
python skills/audio-self-reader/scripts/read_audio.py render.mp4 \
  --out ./qa_audio
```

Generates:
- `qa_audio/audio_dashboard.png` — `1600x920` 4-panel visual diagnostic:
  1. **Waveform & Transients**
  2. **Log Spectrogram (`0–8 kHz`)**
  3. **Short-Term Loudness (`RMS dB`)** with red bands marking `< -42 dB` dead-air gaps (`>= 350ms`)
  4. **Autocorrelation `F0` Pitch Expressiveness Contour (`Hz`)** + optional multimodal dialogue beat markers (when `GEMINI_API_KEY` is set)
- `qa_audio/audio_report.json` — Integrated LUFS, True Peak dBTP, LRA, `pitch_median_hz`, `pitch_std_hz`, transients/min, and `PASS` / `FAIL` verdict

---

## Install as Agent Skills

Copy both folders under `skills/` into your global agent skills directory:

- **Google Antigravity:** `~/.gemini/config/skills/`
- **Claude Code:** `~/.claude/skills/`

---

## License

MIT
