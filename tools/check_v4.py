#!/usr/bin/env python3
"""Check a rendered short against the roblox-v4 targets.

Usage:
    python tools/check_v4.py path/to/test15.mp4 [--night] [--out report_dir]

Needs: Python 3.9+, numpy, and ffmpeg/ffprobe on PATH.

What it measures (target numbers from the roblox-v4 skill):
  1  format: 1080x1920, 60 fps, 130-160 s (a short test render will fail the length line; that is expected)
  2  cuts: candidate cuts/min, median / p10 / p90 / max shot length
  3  white flashes (found and excluded from cuts)
  8  mean saturation 0.54-0.63, clipped highlights <= 1.5 %
  9  mean L* 45-51 day / 32-37 night, L* std 20-24.5
  10 audio: -14..-16 LUFS, LRA <= 3.5 LU, true peak <= -1 dBTP, no silence >= 0.25 s
Plus a per-shot table (length, saturation, L*, clipping) and a contact sheet
(one frame per shot) so every cut can be verified by eye. Cuts found here are
CANDIDATES: the v4 rule is to count only cuts you have checked on the sheet.
Captions, push-ins and the script targets (4-7, 11, 12) are not measured here.
"""
import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np

W, H = 180, 320  # analysis size (keeps 9:16)


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    num, den = v["avg_frame_rate"].split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    return int(v["width"]), int(v["height"]), fps, float(info["format"]["duration"]), has_audio


def frames(path):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H}:flags=area",
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = W * H * 3
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    p.wait()


def lab_L(rgb):
    c = rgb.astype(np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    y = lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722
    f = np.where(y > 216 / 24389, np.cbrt(y), (24389 / 27 * y + 16) / 116)
    return 116 * f - 16


def hsv_s(rgb):
    c = rgb.astype(np.float32)
    mx, mn = c.max(-1), c.min(-1)
    return np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)


def analyse_video(path, fps):
    diffs, flash, stats, thumbs, hists = [], [], [], [], []
    prev_hist = prev_small = None
    for i, f in enumerate(frames(path)):
        L = lab_L(f)
        s = hsv_s(f)
        stats.append((float(s.mean()), float(L.mean()), float(L.std()),
                      float((L > 90).mean()), float((L < 15).mean())))
        flash.append(L.mean() > 92)
        g = f.mean(-1)
        hist = np.concatenate([np.histogram(f[..., k], 32, (0, 256))[0] for k in range(3)]).astype(np.float32)
        hist /= hist.sum()
        hists.append(hist)
        small = g[::4, ::4]
        if prev_hist is None:
            diffs.append(0.0)
        else:
            hd = 0.5 * np.abs(hist - prev_hist).sum()           # 0..1 histogram change
            pd = np.abs(small - prev_small).mean() / 255.0       # 0..1 pixel change
            diffs.append(float(0.6 * hd + 0.4 * pd * 3))
        prev_hist, prev_small = hist, small
        thumbs.append(f[::2, ::2].copy() if i % max(1, int(round(fps / 6))) == 0 else None)
    return np.array(diffs), np.array(flash), np.array(stats), thumbs, np.array(hists)


def find_cuts(diffs, flash, fps):
    n = len(diffs)
    cuts = []
    win = max(3, int(fps * 0.25))
    min_gap = int(fps * 0.3)
    for i in range(1, n):
        if diffs[i] < 0.22:
            continue
        lo, hi = max(1, i - win), min(n, i + win + 1)
        nb = np.concatenate([diffs[lo:i], diffs[i + 1:hi]])
        if len(nb) and diffs[i] < 2.5 * (np.median(nb) + 0.02):
            continue  # part of a fast pan / continuous motion, not a cut
        if flash[max(0, i - 2):i + 3].any():
            continue  # into or out of a white flash: effect, not a cut
        if cuts and i - cuts[-1] < min_gap:
            if diffs[i] > diffs[cuts[-1]]:
                cuts[-1] = i
            continue
        cuts.append(i)
    return cuts


def flash_transitions(flash, hists):
    """Flashes that carry a cut: the frame before and the frame after are different scenes."""
    out = []
    for s0, ln in flash_runs(flash):
        before, after = s0 - 3, s0 + ln + 20  # skip the shrinking blob after the white frames
        if before >= 0 and after < len(hists) and 0.5 * np.abs(hists[after] - hists[before]).sum() > 0.22:
            out.append(s0)
    return out


def flash_runs(flash):
    runs, start = [], None
    for i, v in enumerate(list(flash) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - start))
            start = None
    return runs


def audio_stats(path):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af",
                        "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    tail = r.stderr[r.stderr.rfind("Summary:"):]
    get = lambda pat: float(m.group(1)) if (m := re.search(pat, tail)) else None
    lufs, lra, tp = get(r"I:\s+(-?[\d.]+) LUFS"), get(r"LRA:\s+(-?[\d.]+) LU"), get(r"Peak:\s+(-?[\d.]+) dBFS")
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af",
                        "silencedetect=noise=-45dB:d=0.25", "-f", "null", "-"], capture_output=True, text=True)
    sil = [(float(a), float(b)) for a, b in re.findall(r"silence_end: (-?[\d.]+) \| silence_duration: ([\d.]+)", r.stderr)]
    return lufs, lra, tp, sil


def contact_sheet(thumbs, shots, fps, out_png):
    th, tw = H // 2, W // 2
    tiles = []
    for (a, b) in shots:
        mid = (a + b) // 2
        idx = min((k for k in range(len(thumbs)) if thumbs[k] is not None), key=lambda k: abs(k - mid))
        tiles.append(thumbs[idx])
    cols = 10
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * (th + 4), cols * (tw + 4), 3), 30, np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        sheet[r * (th + 4):r * (th + 4) + th, c * (tw + 4):c * (tw + 4) + tw] = t[:th, :tw]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{sheet.shape[1]}x{sheet.shape[0]}", "-i", "-", out_png], stdin=subprocess.PIPE)
    p.communicate(sheet.tobytes())


def line(ok, text):
    return f"[{'PASS' if ok else 'FAIL'}] {text}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--night", action="store_true", help="use the night/space L* band (32-37)")
    ap.add_argument("--out", help="report folder (default: <video>_v4check next to the video)")
    a = ap.parse_args()
    out = a.out or os.path.splitext(a.video)[0] + "_v4check"
    os.makedirs(out, exist_ok=True)

    w, h, fps, dur, has_audio = probe(a.video)
    diffs, flash, st, thumbs, hists = analyse_video(a.video, fps)
    n = len(diffs)
    hard = find_cuts(diffs, flash, fps)
    via_flash = flash_transitions(flash, hists)
    cuts = sorted(hard + via_flash)
    bounds = [0] + cuts + [n]
    shots = [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]
    lens = np.array([(b - a_) / fps for a_, b in shots])
    sat, Lm, Ls, clip, deep = st.mean(0)
    rep = []
    rep.append(f"v4 check: {a.video}")
    rep.append("")
    rep.append("1  FORMAT")
    rep.append(line((w, h) == (1080, 1920), f"size {w}x{h} (target 1080x1920)"))
    rep.append(line(abs(fps - 60) < 0.5, f"fps {fps:.2f} (target 60)"))
    rep.append(line(130 <= dur <= 160, f"length {dur:.1f} s (target 130-160 s; test renders fail this, ignore)"))
    rep.append("")
    rep.append("2  CUTS (candidates - verify each on contact_sheet.png)")
    cpm = len(cuts) / (dur / 60) if dur else 0
    rep.append(line(36 <= cpm <= 40, f"{len(cuts)} cuts, {cpm:.1f} per min (target 36-40)"))
    hard_share = len(hard) / len(cuts) if cuts else 1.0
    rep.append(line(hard_share >= 0.95, f"{len(hard)} hard cuts, {len(via_flash)} via white flash = {hard_share * 100:.0f} % hard (target >= 95 %)"))
    rep.append(line(1.3 <= np.median(lens) <= 1.6, f"median shot {np.median(lens):.2f} s (target 1.3-1.6)"))
    rep.append(line(np.percentile(lens, 10) >= 0.6, f"p10 {np.percentile(lens, 10):.2f} s (target >= 0.6)"))
    rep.append(line(np.percentile(lens, 90) <= 2.6, f"p90 {np.percentile(lens, 90):.2f} s (target <= 2.6)"))
    rep.append(line(lens.max() <= 4.7, f"longest {lens.max():.2f} s (target <= 4.7)"))
    rep.append("")
    rep.append("3  WHITE FLASHES")
    fr = flash_runs(flash)
    if not fr:
        rep.append("     none found")
    for s0, ln in fr:
        rep.append(line(12 <= ln <= 14, f"flash at {s0 / fps:.2f} s, {ln} white frames (target 12-14)"))
    rep.append("")
    rep.append("8/9  COLOUR AND LIGHT (whole video)")
    rep.append(line(0.54 <= sat <= 0.63, f"mean saturation {sat:.3f} (target 0.54-0.63)"))
    rep.append(line(clip <= 0.015, f"clipped highlights {clip * 100:.2f} % (target <= 1.5 %)"))
    band = (32, 37) if a.night else (45, 51)
    rep.append(line(band[0] <= Lm <= band[1], f"mean L* {Lm:.1f} (target {band[0]}-{band[1]}, {'night' if a.night else 'day'})"))
    rep.append(line(20 <= Ls <= 24.5, f"L* std {Ls:.1f} (target 20-24.5)"))
    rep.append(f"       deep shadow (L*<15) {deep * 100:.1f} % (day 5-16 %, night 34-40 %)")
    rep.append("")
    rep.append("10  AUDIO")
    if has_audio:
        lufs, lra, tp, sil = audio_stats(a.video)
        rep.append(line(lufs is not None and -16 <= lufs <= -14, f"loudness {lufs} LUFS (target -14 to -16)"))
        rep.append(line(lra is not None and lra <= 3.5, f"LRA {lra} LU (target <= 3.5)"))
        rep.append(line(tp is not None and tp <= -1.0, f"true peak {tp} dBTP (target <= -1.0)"))
        rep.append(line(not sil, f"{len(sil)} silences >= 0.25 s" + (": " + ", ".join(f"at {e - d:.2f}s ({d:.2f}s long)" for e, d in sil[:10]) if sil else "")))
    else:
        rep.append("[FAIL] no audio stream")
    rep.append("")
    rep.append("PER SHOT  (shot  start-end s  length  sat  L*  clip%)")
    for k, (s0, s1) in enumerate(shots, 1):
        m = st[s0:s1].mean(0)
        flag = "  <- sat low" if m[0] < 0.54 else ("  <- sat high" if m[0] > 0.63 else "")
        flag += "  <- clipping" if m[3] > 0.015 else ""
        rep.append(f"  {k:3d}  {s0 / fps:6.2f}-{s1 / fps:6.2f}  {(s1 - s0) / fps:4.2f}s  {m[0]:.3f}  {m[1]:5.1f}  {m[3] * 100:5.2f}{flag}")
    rep.append("")
    rep.append("Not measured here: captions (4-6), push-ins/shake (7), script (11), USER rules (12).")

    text = "\n".join(rep)
    with open(os.path.join(out, "report.txt"), "w") as fh:
        fh.write(text + "\n")
    contact_sheet(thumbs, shots, fps, os.path.join(out, "contact_sheet.png"))
    print(text)
    print(f"\nWrote {out}/report.txt and {out}/contact_sheet.png")


if __name__ == "__main__":
    sys.exit(main())
