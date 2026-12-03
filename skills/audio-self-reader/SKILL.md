---
name: audio-self-reader
description: >
  Gives the agent true machine ears and spectrogram vision so it can READ its
  own audio and any reference video's audio. Renders a 4-panel visual
  `audio_dashboard.png` (Waveform + Mel-Spectrogram + RMS Loudness dB with
  dead-air flags + Pitch F0 expressiveness contour + Whisper word markers) and
  `audio_report.json` (LUFS, True Peak dBTP, LRA, dead-air gaps >300ms, WPM,
  pitch variance Hz to catch robotic monotone voices, tail cutoff check, and
  full word-timestamped transcript). Mandatory on every voiceover and final MP4.
---

# Audio Self-Reader — How the Agent Reads Its Own Audio

An AI agent cannot put on headphones, so it must turn sound into **measured
acoustics + a visual 4-panel spectrogram dashboard (`audio_dashboard.png`)** and
inspect both before shipping any audio or video.

## Quick Run

```powershell
python "skills/audio-self-reader/scripts/read_audio.py" `
  path\to\video_or_audio.mp4 --out path\to\audio_audit --max-sec 90
```

## Outputs You MUST Inspect (`read_file` on `audio_dashboard.png` + `audio_report.json`)

1. **`audio_dashboard.png` (1600x920 visual acoustic chart):**
   - **Panel 1 — Waveform & Peak Envelope:** Instantly reveals clipping bricks, asymmetrical DC offset, or abrupt un-faded cuts.
   - **Panel 2 — Mel Spectrogram (0–8 kHz):** Reveals mud (<100 Hz boom), missing vocal presence (2–4 kHz), harsh sibilance, or BGM drowning out voice formants.
   - **Panel 3 — Short-Term Loudness (RMS dB):** Highlights every dead-air gap (`< -42 dB` for `> 300ms`) in bright red so pacing holes jump out visually.
   - **Panel 4 — Vocal Pitch `F0` Contour (Hz):** Flat horizontal lines = robotic monotone AI slop (`pitch_std_hz < 18 Hz`). Expressive human/character acting shows lively arcs (`pitch_std_hz >= 25–65 Hz`).
2. **`audio_report.json` — Hard Gates:**
   - `integrated_lufs`: Must be `-14.0 ± 1.0 LUFS` (`[-15.0, -13.0]`).
   - `true_peak_dbtp`: Must be `<= -1.0 dBTP` (aim `-1.5 dBTP` before AAC mux).
   - `dead_air_gaps_over_350ms`: Lists exact `[start, end, dur]` timestamps of momentum-killing pauses.
   - `pitch_std_hz`: Flags monotone narration if `< 18.0 Hz`.
   - `tail_drop_to_silence`: Fails if the audio dies `> 0.35s` before the video ends.
   - `transcript`: Full Whisper word-by-word transcript (passes float32 numpy directly to `faster_whisper` to avoid Windows PyAV `metadata_errors` crashes).

## Fixes When Audio Fails

- **Monotone voice (`pitch_std_hz < 18`):** Switch voice / add multi-character dialogue contrast (e.g., calm narrator vs panicked student vs booming authority character) and punctuation-driven cadence.
- **Dead air (`> 350ms` in Shorts):** Trim inter-line gaps to `80–160ms` with `15ms` cosine fades; only hold `350–500ms` intentionally before a punchline or horror sting (fill with room tone / riser).
- **BGM fighting voice:** Sidechain-duck BGM by `9–11 dB` (`ratio=5`) with `apad` padded to full film length, and high-pass BGM at `90 Hz` + dip `-3 dB` at `2.8 kHz` where vocal clarity lives.
