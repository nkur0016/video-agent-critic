---
name: visual-self-critic
description: >
  Gives the agent true visual self-inspection and reference-comparison eyes on
  any video (MP4/WebM). Extracts 4fps hook strips (0-6s), shot-by-shot beat
  contact sheets, 1:1 zoomed crops of text/faces/edges, optical-flow camera
  motion, static-hold violations, edge-clipping alerts, and side-by-side
  reference comparison sheets (`vs_reference.jpg`). Mandatory before claiming
  any video looks realistic, expressive, or high-retention.
---

# Visual Self-Critic — Agent Eyes for Video Production & Reverse-Engineering

An AI agent cannot watch an MP4 in real time. Without converting time into
spatial contact sheets, zoomed 1:1 crops, and optical-flow curves, the agent is
blind and guesses. **Never certify a video without running `inspect_visuals.py`
and opening every output sheet with `read_file`.**

## Quick Run

```powershell
# 1. Inspect a rendered video (Short or Long)
python "skills/visual-self-critic/scripts/inspect_visuals.py" `
  path\to\video.mp4 --out path\to\visual_audit

# 2. Side-by-side comparison against a viral reference video
python "skills/visual-self-critic/scripts/inspect_visuals.py" `
  path\to\our_video.mp4 --ref path\to\reference.mp4 --out path\to\visual_audit
```

## Outputs You MUST Open with `read_file`

1. `strip_hook_4fps.jpg` — First 6.0 seconds at 4 fps (24 frames, 0.25s steps).
   - **Check:** Is frame 0.00s already mid-action in a rich scene? Or is it black, a title card, or a static slide?
   - **Check:** Does something visibly move or cut by 1.5s?
2. `sheet_shots.jpg` — Start, middle, and end frame of each detected shot with timestamps & motion labels.
   - **Check:** Does every frame look like a cohesive film/animation world (characters, depth, lighting, staging), NEVER a PowerPoint card, floating HUD badge, or empty background?
   - **Check:** Do characters have connected limbs, expressive eyes/brows/mouths, consistent proportions, and clean outlines?
3. `crops_1to1.jpg` — Full-resolution 1:1 crops of the top header band, center focal subject/face, caption zone, and frame borders.
   - **Check:** Zero clipped letters at left/right/top edges, zero caption-over-face collisions, zero double-stroke rig seams.
4. `vs_reference.jpg` (when `--ref` is supplied) — Top row = Reference frames, Bottom row = Our frames at matching normalized beats, annotated with brightness, contrast, colorfulness, and motion speed.
   - **Rule:** If our row looks flatter, emptier, or stiffer than the reference row, **fail the pass and fix the scene code before delivering.**
5. `visual_report.json` — Deterministic pass/fail gates:
   - `black_or_blank_opening`: FAIL if frame 0–0.25s mean luma < 12 (unless matched to reference cold-open fade < 0.3s).
   - `static_runs_over_2s`: FAIL for Shorts if >2.0s passes with near-zero pixel motion.
   - `max_shot_sec`: flags shots exceeding niche cadence.
   - `flashes_per_sec`: FAIL if >3 full-frame flashes in 1s (photosensitivity).

## Mandatory 5-Sentence Honest Critique Protocol

After viewing `strip_hook_4fps.jpg`, `sheet_shots.jpg`, and `crops_1to1.jpg`:
1. Describe frame `0.0s` literally as a stranger scrolling on a phone would see it muted.
2. Name the weakest shot by timestamp and state *why* it looks artificial, flat, or stiff.
3. Verify character/subject staging: foreground/midground/background separation, eye line, and expression changes.
4. Verify typography/captions (if any): single clean style, safe margins, zero overlap with faces or props.
5. State `VISUAL VERDICT: PASS` only when both `visual_report.json` passes AND your visual inspection confirms it matches or beats the reference look.
