#!/usr/bin/env python3
"""audio-self-reader: 4-panel visual audio_dashboard.png + LUFS/TP/Pitch/Dead-Air + optional Gemini Audio Reader.

Zero ctranslate2/numba deadlock on Windows — completes in ~3-6 seconds!
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from PIL import Image, ImageDraw
from scipy import signal


def _load_gemini_key() -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"].strip()
    for p in (Path(".env"),):
        if p.exists():
            for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.strip().startswith("GEMINI_API_KEY="):
                    return ln.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def gemini_audio_transcript(mp3_bytes: bytes) -> dict:
    key = _load_gemini_key()
    if not key:
        return {"lines": [], "speakers_summary": "no_gemini_key"}
    b64 = base64.b64encode(mp3_bytes).decode("ascii")
    prompt = (
        "Listen carefully to this audio clip and return strict JSON only:\n"
        '{"detected_language":"hi/en/hinglish","voice_delivery_critique":"1 sentence on acting/emotion/naturalness",'
        '"bgm_and_sfx_notes":"1 sentence on BGM mood and key SFX hits",'
        '"lines":[{"start":0.0,"end":2.5,"speaker":"S1","emotion":"excited/scared/angry/calm","text":"exact spoken words"}]}'
    )
    body = {
        "contents": [{"parts": [{"inline_data": {"mime_type": "audio/mp3", "data": b64}}, {"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    try:
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}",
            json=body,
            timeout=35,
        )
        if r.ok:
            txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(txt)
            if isinstance(parsed, list):
                return {"lines": parsed}
            if isinstance(parsed, dict):
                return parsed
    except Exception as e:
        return {"lines": [], "error": str(e)[:120]}
    return {"lines": []}


def measure_ebur128(path: Path, max_sec: float) -> tuple[float | None, float | None, float | None]:
    cmd = ["ffmpeg", "-hide_banner", "-nostats"]
    if max_sec > 0:
        cmd += ["-t", f"{max_sec:.2f}"]
    cmd += ["-i", str(path), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True, errors="replace").stderr
    tail = err[err.rfind("Summary:") :]
    i_m = re.search(r"I:\s*(-?[\d.]+)\s*LUFS", tail)
    p_m = re.search(r"Peak:\s*(-?[\d.]+|-inf)\s*dBFS", tail)
    l_m = re.search(r"LRA:\s*(-?[\d.]+)\s*LU", tail)
    lufs = float(i_m.group(1)) if i_m else None
    tp = float(p_m.group(1)) if (p_m and p_m.group(1) != "-inf") else -99.0
    lra = float(l_m.group(1)) if l_m else None
    return lufs, tp, lra


def estimate_f0_contour(y: np.ndarray, sr: int, hop: int, rms_db: np.ndarray) -> np.ndarray:
    win = int(0.064 * sr)
    min_lag, max_lag = int(sr / 380), int(sr / 80)
    n_steps = len(rms_db)
    f0 = np.full(n_steps, np.nan, dtype=np.float32)
    hann = np.hanning(win)
    for i in range(n_steps):
        if rms_db[i] < -35.0:
            continue
        s0 = i * hop
        seg = y[s0 : s0 + win]
        if len(seg) < win:
            break
        w = (seg - seg.mean()) * hann
        ac = np.correlate(w, w, mode="full")[win - 1 :]
        if ac[0] <= 1e-8:
            continue
        sub = ac[min_lag:max_lag]
        pk = int(np.argmax(sub)) + min_lag
        if ac[pk] / ac[0] >= 0.32:
            f0[i] = sr / float(pk)
    return f0


def draw_dashboard(
    out_png: Path,
    y: np.ndarray,
    sr: int,
    rms_db: np.ndarray,
    f0: np.ndarray,
    dead_gaps: list[dict],
    lines_out: list[dict],
    summary_title: str,
) -> None:
    W, H = 1600, 920
    img = Image.new("RGB", (W, H), (15, 18, 26))
    d = ImageDraw.Draw(img)
    dur = len(y) / sr
    margin_l, margin_r = 70, 30
    pw = W - margin_l - margin_r

    d.rectangle([0, 0, W, 42], fill=(24, 30, 44))
    d.text((18, 12), summary_title, fill=(240, 245, 255))

    panels = [
        ("1. WAVEFORM & TRANSIENTS", 58, 228),
        ("2. LOG SPECTROGRAM (0 - 8 kHz)", 252, 462),
        ("3. SHORT-TERM LOUDNESS (RMS dB) — RED = DEAD AIR (< -42 dB)", 486, 676),
        ("4. PITCH EXPRESSIVENESS CONTOUR F0 (Hz) & DIALOGUE BEATS", 700, 890),
    ]
    for title, y0, y1 in panels:
        d.rectangle([margin_l, y0, margin_l + pw, y1], fill=(22, 26, 36), outline=(52, 60, 82))
        d.text((margin_l + 8, y0 + 6), title, fill=(170, 190, 225))

    # Panel 1: Waveform
    _, wy0, wy1 = panels[0]
    wmid = (wy0 + 24 + wy1) // 2
    wh = (wy1 - (wy0 + 24)) // 2 - 4
    step = max(1, len(y) // pw)
    for x in range(pw):
        seg = y[x * step : (x + 1) * step]
        if not len(seg):
            continue
        mn, mx = float(seg.min()), float(seg.max())
        d.line([margin_l + x, int(wmid - mx * wh), margin_l + x, int(wmid - mn * wh)], fill=(78, 186, 255))

    # Panel 2: Spectrogram
    _, sy0, sy1 = panels[1]
    sy_top = sy0 + 24
    sh = sy1 - sy_top - 2
    _, _, Sxx = signal.spectrogram(y, fs=sr, nperseg=512, noverlap=384)
    S_db = 10.0 * np.log10(Sxx + 1e-12)
    S_db -= S_db.max()
    norm = np.clip((S_db + 65.0) / 65.0, 0.0, 1.0)[::-1, :]
    spec_rgb = np.zeros((norm.shape[0], norm.shape[1], 3), dtype=np.uint8)
    spec_rgb[..., 0] = (np.clip(norm * 1.6 - 0.3, 0, 1) * 255).astype(np.uint8)
    spec_rgb[..., 1] = (np.clip(norm * 1.2 - 0.1, 0, 1) * 210).astype(np.uint8)
    spec_rgb[..., 2] = (np.clip(0.22 + norm * 0.9, 0, 1) * 255).astype(np.uint8)
    spec_im = Image.fromarray(spec_rgb).resize((pw - 2, sh), Image.Resampling.BILINEAR)
    img.paste(spec_im, (margin_l + 1, sy_top))

    # Panel 3: RMS dB + dead air
    _, ry0, ry1 = panels[2]
    ry_top = ry0 + 24
    rh = ry1 - ry_top - 6
    for g in dead_gaps:
        gx0 = margin_l + int((g["start"] / dur) * pw)
        gx1 = margin_l + int((g["end"] / dur) * pw)
        d.rectangle([gx0, ry_top, max(gx0 + 2, gx1), ry1 - 2], fill=(110, 28, 38))
    for db_val, col, lbl in [(-14.0, (90, 220, 130), "-14dB"), (-42.0, (235, 90, 90), "-42dB")]:
        yy = ry_top + int((1.0 - (db_val + 65.0) / 65.0) * rh)
        d.line([margin_l, yy, margin_l + pw, yy], fill=col)
        d.text((8, yy - 6), lbl, fill=col)
    pts = []
    for i, val in enumerate(rms_db):
        xx = margin_l + int((i / max(1, len(rms_db) - 1)) * pw)
        vn = np.clip((val + 65.0) / 65.0, 0.0, 1.0)
        pts.append((xx, ry_top + int((1.0 - vn) * rh)))
    if len(pts) > 1:
        d.line(pts, fill=(255, 214, 92), width=2)

    # Panel 4: Pitch F0 + speaker beat markers
    _, py0, py1 = panels[3]
    py_top = py0 + 24
    ph = py1 - py_top - 22
    for i, hz in enumerate(f0):
        if np.isnan(hz):
            continue
        xx = margin_l + int((i / max(1, len(f0) - 1)) * pw)
        hn = np.clip((hz - 80.0) / 300.0, 0.0, 1.0)
        yy = py_top + int((1.0 - hn) * ph)
        d.ellipse([xx - 2, yy - 2, xx + 2, yy + 2], fill=(178, 136, 255))

    last_wx = -100
    for ln in lines_out:
        wx = margin_l + int((float(ln.get("start", 0)) / max(0.01, dur)) * pw)
        if wx - last_wx >= 85 and wx < margin_l + pw - 55:
            d.line([wx, py1 - 22, wx, py1 - 2], fill=(95, 130, 175))
            lbl = f"{ln.get('speaker','S1')}:{ln.get('emotion','')[:6]}"
            d.text((wx + 3, py1 - 17), lbl[:13], fill=(220, 232, 248))
            last_wx = wx

    for sec in range(0, int(dur) + 1, max(2, int(dur // 12) or 2)):
        tx = margin_l + int((sec / max(0.01, dur)) * pw)
        d.text((tx - 8, H - 18), f"{sec}s", fill=(150, 165, 190))

    img.save(out_png)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("media", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-sec", type=float, default=75.0)
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--no-strict-lufs", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    wav = args.out / "_mono16k.wav"
    mp3 = args.out / "_clip.mp3"
    t_arg = ["-t", f"{args.max_sec:.2f}"] if args.max_sec > 0 else []
    subprocess.run(["ffmpeg", "-y", "-v", "error", *t_arg, "-i", str(args.media), "-vn", "-ac", "1", "-ar", "16000", str(wav)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", *t_arg, "-i", str(args.media), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", str(mp3)], check=True)

    y, sr = sf.read(str(wav), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    dur = len(y) / sr

    lufs, tp, lra = measure_ebur128(args.media, args.max_sec)
    hop = int(0.05 * sr)
    n_steps = max(1, (len(y) - hop) // hop)
    rms_db = np.array(
        [20.0 * np.log10(np.sqrt(np.mean(y[i * hop : i * hop + hop * 2] ** 2)) + 1e-9) for i in range(n_steps)],
        dtype=np.float32,
    )

    dead_gaps = []
    g_start = None
    for i, val in enumerate(rms_db):
        if val < -42.0:
            if g_start is None:
                g_start = i * 0.05
        else:
            if g_start is not None and (i * 0.05 - g_start) >= 0.35:
                dead_gaps.append({"start": round(g_start, 2), "end": round(i * 0.05, 2), "dur": round(i * 0.05 - g_start, 2)})
            g_start = None
    if g_start is not None and (dur - g_start) >= 0.35:
        dead_gaps.append({"start": round(g_start, 2), "end": round(dur, 2), "dur": round(dur - g_start, 2)})

    f0 = estimate_f0_contour(y, sr, hop, rms_db)
    voiced = f0[~np.isnan(f0)]
    pitch_med = round(float(np.median(voiced)), 1) if len(voiced) else 0.0
    pitch_std = round(float(np.std(voiced)), 1) if len(voiced) else 0.0
    transients = int((np.maximum(0.0, np.diff(rms_db)) > 6.5).sum())

    asr = {"lines": []} if args.no_asr else gemini_audio_transcript(mp3.read_bytes())
    lines_out = asr.get("lines") or []
    word_count = sum(len(str(x.get("text", "")).split()) for x in lines_out)
    wpm = round(word_count / max(0.1, dur / 60.0), 1)
    tail_dead = bool(dead_gaps and dead_gaps[-1]["end"] >= round(dur - 0.08, 2) and dead_gaps[-1]["dur"] > 0.5)

    fails = []
    if not args.no_strict_lufs:
        if lufs is None or abs(lufs - (-14.0)) > 1.2:
            fails.append(f"integrated_lufs={lufs} outside -14.0 +/- 1.2 LUFS")
        if tp is not None and tp > -0.95:
            fails.append(f"true_peak={tp} dBTP exceeds -1.0 dBTP ceiling")
    if pitch_std < 15.0 and dur > 8.0:
        fails.append(f"monotone robotic voice detected: pitch_std={pitch_std} Hz (< 15 Hz)")
    if tail_dead:
        fails.append(f"audio drops to dead silence before end: {dead_gaps[-1]}")

    title = (
        f"AUDIO SELF-READER | {args.media.name} ({dur:.1f}s) | LUFS: {lufs} | TP: {tp} dBTP | "
        f"Pitch: {pitch_med}Hz (std {pitch_std}Hz) | WPM: {wpm} | DeadGaps: {len(dead_gaps)}"
    )
    dash_path = args.out / "audio_dashboard.png"
    draw_dashboard(dash_path, y, sr, rms_db, f0, dead_gaps, lines_out, title)
    wav.unlink(missing_ok=True)
    mp3.unlink(missing_ok=True)

    rep = {
        "verdict": "FAIL" if fails else "PASS",
        "fails": fails,
        "duration_analyzed_sec": round(dur, 2),
        "integrated_lufs": lufs,
        "true_peak_dbtp": tp,
        "loudness_range_lu": lra,
        "pitch_median_hz": pitch_med,
        "pitch_std_hz": pitch_std,
        "words_per_min": wpm,
        "word_count": word_count,
        "detected_language": asr.get("detected_language", "unknown"),
        "voice_delivery_critique": asr.get("voice_delivery_critique", ""),
        "bgm_and_sfx_notes": asr.get("bgm_and_sfx_notes", ""),
        "transients_per_min": round(transients / max(0.1, dur / 60.0), 1),
        "dead_air_gaps_over_350ms": dead_gaps,
        "dashboard_png": str(dash_path),
        "transcript_lines": lines_out,
    }
    (args.out / "audio_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "transcript_lines"}, indent=2, ensure_ascii=False))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
