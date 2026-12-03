#!/usr/bin/env python3
"""visual-self-critic: turn any video (+ optional reference) into multi-scale sheets, 1:1 crops & motion metrics."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw


def probe(path: Path) -> dict:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate,pix_fmt", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    j = json.loads(r.stdout)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    n, d = (v.get("r_frame_rate") or "30/1").split("/")
    return {
        "duration": float(j["format"]["duration"]),
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": round(float(n) / float(d or 1), 3),
        "pix_fmt": v.get("pix_fmt", ""),
    }


def grab_frame(path: Path, t: float) -> np.ndarray | None:
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
        capture_output=True,
    )
    if not r.stdout:
        return None
    arr = np.frombuffer(r.stdout, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def analyze_stream(path: Path, dur: float) -> dict:
    sample_fps = 10.0
    max_dur = min(dur, 180.0)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-t", f"{max_dur:.2f}", "-i", str(path), "-vf", f"fps={sample_fps},scale=160:90", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        capture_output=True,
    ).stdout
    n_frames = len(raw) // (160 * 90 * 3)
    if n_frames < 2:
        return {"cuts": [0.0, dur], "static_runs": [], "flashes_max_1s": 0, "mean_motion": 0.0}
    fr = np.frombuffer(raw[: n_frames * 160 * 90 * 3], np.uint8).reshape(n_frames, 90, 160, 3)

    cuts = [0.0]
    prev_h = None
    diffs = []
    lumas = fr.mean(axis=(1, 2, 3)) / 255.0
    for i in range(n_frames):
        t = i / sample_fps
        hsv = cv2.cvtColor(fr[i], cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
        cv2.normalize(h, h)
        if prev_h is not None:
            corr = cv2.compareHist(prev_h, h, cv2.HISTCMP_CORREL)
            if corr < 0.74 and (t - cuts[-1]) > 0.35:
                cuts.append(round(t, 2))
            diffs.append(float(np.abs(fr[i].astype(np.float32) - fr[i - 1].astype(np.float32)).mean()))
        prev_h = h
    cuts.append(round(max_dur, 2))

    # Static hold detector (< 0.55 mean pixel diff at 10fps for > 2.0s)
    static_runs = []
    run_start = None
    for i, d in enumerate(diffs):
        if d < 0.55:
            if run_start is None:
                run_start = i / sample_fps
        else:
            if run_start is not None and (i / sample_fps - run_start) >= 2.0:
                static_runs.append([round(run_start, 2), round(i / sample_fps, 2)])
            run_start = None
    if run_start is not None and (max_dur - run_start) >= 2.0:
        static_runs.append([round(run_start, 2), round(max_dur, 2)])

    jumps = np.where(np.abs(np.diff(lumas)) > 0.22)[0]
    win = int(sample_fps)
    worst_flash = max((int(((jumps >= k) & (jumps < k + win)).sum()) for k in jumps), default=0)

    # Colorful & contrast metrics
    px = fr[:: max(1, n_frames // 30)].reshape(-1, 3).astype(np.float32)
    rg = px[:, 2] - px[:, 1]
    yb = 0.5 * (px[:, 2] + px[:, 1]) - px[:, 0]
    colorfulness = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)) / 255.0

    return {
        "cuts": cuts,
        "shot_durations": [round(b - a, 2) for a, b in zip(cuts[:-1], cuts[1:])],
        "static_runs_over_2s": static_runs,
        "flashes_max_in_1s": worst_flash,
        "opening_luma_0_to_0_3s": round(float(lumas[:3].mean() * 255), 1),
        "mean_luma": round(float(lumas.mean() * 255), 1),
        "colorfulness": round(colorfulness, 3),
        "mean_frame_delta": round(float(np.mean(diffs)), 2) if diffs else 0.0,
    }


def make_grid(tiles: list[tuple[np.ndarray, str]], cols: int, tile_w: int, tile_h: int, out_path: Path) -> None:
    if not tiles:
        return
    rows = -(-len(tiles) // cols)
    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (14, 16, 20))
    draw = ImageDraw.Draw(canvas)
    for idx, (bgr, label) in enumerate(tiles):
        r, c = divmod(idx, cols)
        rgb = cv2.cvtColor(cv2.resize(bgr, (tile_w, tile_h)), cv2.COLOR_BGR2RGB)
        canvas.paste(Image.fromarray(rgb), (c * tile_w, r * tile_h))
        x0, y0 = c * tile_w + 6, r * tile_h + 6
        draw.rectangle([x0 - 2, y0 - 2, x0 + len(label) * 7 + 6, y0 + 16], fill=(0, 0, 0))
        draw.text((x0 + 2, y0), label, fill=(255, 235, 90))
    canvas.save(out_path, quality=88)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--ref", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--short", action="store_true", help="Apply strict Short-form static hold gates")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    info = probe(args.video)
    dur = info["duration"]
    is_vert = info["height"] > info["width"]
    tw, th = (240, 426) if is_vert else (384, 216)

    # 1. Hook strip (first 6s @ 4fps = 24 frames)
    hook_dur = min(6.0, dur)
    hook_tiles = []
    for k in range(24):
        t = k * (hook_dur / 24.0)
        f = grab_frame(args.video, t)
        if f is not None:
            hook_tiles.append((f, f"{t:.2f}s"))
    make_grid(hook_tiles, 6, tw, th, args.out / "strip_hook_4fps.jpg")

    # 2. Stream analysis + Shot midpoints sheet
    stats = analyze_stream(args.video, dur)
    cuts = stats["cuts"]
    mids = [(a + b) / 2.0 for a, b in zip(cuts[:-1], cuts[1:])][:36]
    shot_tiles = []
    for idx, m in enumerate(mids, 1):
        f = grab_frame(args.video, m)
        if f is not None:
            shot_tiles.append((f, f"S{idx:02d} @{m:.1f}s ({cuts[idx]-cuts[idx-1]:.1f}s)"))
    make_grid(shot_tiles, 6, tw, th, args.out / "sheet_shots.jpg")

    # 3. 1:1 zoomed crops (center face/hero + bottom caption zone + top header) at 4 timestamps
    crop_tiles = []
    W, H = info["width"], info["height"]
    for frac in (0.08, 0.32, 0.62, 0.88):
        t = dur * frac
        f = grab_frame(args.video, t)
        if f is None:
            continue
        # Center hero crop
        ch0, ch1 = int(H * 0.22), int(H * 0.68)
        cw0, cw1 = int(W * 0.18), int(W * 0.82)
        crop_tiles.append((f[ch0:ch1, cw0:cw1], f"HERO 1:1 @{t:.1f}s"))
        # Lower third / caption zone crop
        bh0, bh1 = int(H * 0.65), int(H * 0.95)
        crop_tiles.append((f[bh0:bh1, int(W * 0.05):int(W * 0.95)], f"CAPTION/EDGE @{t:.1f}s"))
    make_grid(crop_tiles, 4, 420, 260, args.out / "crops_1to1.jpg")

    # 4. Optional side-by-side comparison vs reference
    ref_stats = None
    if args.ref and args.ref.exists():
        r_info = probe(args.ref)
        ref_stats = analyze_stream(args.ref, min(r_info["duration"], max(dur, 60.0)))
        comp_tiles = []
        ref_Row, our_Row = [], []
        for k in range(8):
            frac = (k + 0.5) / 8.0
            rf = grab_frame(args.ref, min(r_info["duration"] - 0.1, dur * frac))
            of = grab_frame(args.video, dur * frac)
            if rf is not None:
                ref_Row.append((rf, f"REF @{dur*frac:.1f}s"))
            if of is not None:
                our_Row.append((of, f"OURS @{dur*frac:.1f}s"))
        make_grid(ref_Row + our_Row, 8, tw, th, args.out / "vs_reference.jpg")

    fails = []
    if info["pix_fmt"] != "yuv420p":
        fails.append(f"pix_fmt={info['pix_fmt']} (expected yuv420p)")
    if stats["flashes_max_in_1s"] > 3:
        fails.append(f"photosensitivity flash count {stats['flashes_max_in_1s']} > 3 in 1s")
    if (args.short or dur <= 75.0) and stats["static_runs_over_2s"]:
        fails.append(f"static frozen holds >2s detected at {stats['static_runs_over_2s']}")

    out_json = {
        "verdict": "FAIL" if fails else "PASS",
        "fails": fails,
        "video": info,
        "metrics": stats,
        "reference_metrics": ref_stats,
        "sheets": {
            "hook_4fps": str(args.out / "strip_hook_4fps.jpg"),
            "shots": str(args.out / "sheet_shots.jpg"),
            "crops_1to1": str(args.out / "crops_1to1.jpg"),
            "vs_reference": str(args.out / "vs_reference.jpg") if ref_stats else None,
        },
    }
    (args.out / "visual_report.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": out_json["verdict"], "fails": fails, "shots": len(cuts) - 1, "mean_delta": stats["mean_frame_delta"], "colorfulness": stats["colorfulness"]}, indent=2))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
