#!/usr/bin/env python3
"""Check a rendered short against the roblox-v5 targets.

Usage:
    python tools/check_v5.py path/to/final.mp4 [--night] [--test]
        [--watermark branding/watermark_AreTeeStories_1080x1920.png]
        [--voice voice.wav --sfx sfx.wav [--music music.wav]]
        [--out report_dir]

Needs: Python 3.9+, numpy, and ffmpeg/ffprobe on PATH. Nothing else.

What it measures (target numbers from the roblox-v5 skill):
  1  format: 1080x1920, 60 fps, 130-160 s (110-175 s acceptable; --test skips the length line)
  2  cuts: candidate cuts/min, median / p10 / p90 / max shot length
  3  hard cuts vs white-flash transitions, flash length
  4  share of cuts within +-2 frames of a caption word change
  5  one-word captions: words/s, caption on >= 99 % of frames
  6  caption position (y 0.678 +- 0.01), word-box height, no coloured word
  7  camera per shot: push-in share and speed, pull-outs, near-still holds,
     dutch roll, easing (non-constant speed), crash pushes, shake
  8  saturation 0.54-0.63 and clipping <= 1.5 % in EVERY shot
  9  mean L* 45-51 day / 32-37 night, L* std 20-24.5
  10 audio: -14..-16 LUFS, LRA <= 3.5 LU, true peak <= -1 dBTP, silences >= 0.25 s;
     with --voice/--sfx stems: every SFX >= 4 LU under the voice while it speaks,
     and every SFX peak >= 3 dB under the voice's typical speech peak
  12 motion: changed frames per second in every shot (target >= 50)
  15 watermark: present at the exact middle on every part of the video and never
     moving (with --watermark: matched against the PNG, plus its opacity)
Cuts are CANDIDATES: count only cuts you have checked on contact_sheet.png.
Camera, caption and watermark numbers are estimates from the picture; check any
FAIL by eye before changing the edit. Not measured: script / story (11, 14),
clipping and hair (12), phone-size readability (13).
"""
import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np

W, H = 180, 320            # colour / cut analysis size (9:16)
CW, CH = 108, 192          # camera analysis size (1/10 of 1080x1920)
BAND_Y0, BAND_Y1 = 860, 1440   # native rows read for captions + watermark
BAND_SCALE = 2                 # read that band at half resolution
CAP_Y0, CAP_Y1 = 0.62, 0.74    # caption band (fraction of height)
WM_BOX = (355, 915, 724, 1004)  # watermark group x0, y0, x1, y1 at 1080x1920


# ---------------------------------------------------------------- decoding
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


def raw_frames(path, vf, w, h, fmt="rgb24"):
    ch = {"rgb24": 3, "gray": 1, "rgba": 4}[fmt]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", vf, "-pix_fmt", fmt,
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    size = w * h * ch
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        a = np.frombuffer(buf, np.uint8).reshape(h, w, ch)
        yield a[..., 0] if ch == 1 else a
    p.wait()


# ---------------------------------------------------------------- colour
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


# ---------------------------------------------------------------- image helpers
def box_blur(img, r):
    """Mean filter of size (2r+1)^2 with edge padding, via cumulative sums."""
    p = np.pad(img.astype(np.float64), r + 1, mode="edge")
    c = p.cumsum(0).cumsum(1)
    k = 2 * r + 1
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return (s / (k * k))[:img.shape[0], :img.shape[1]]


def dilate(mask, r):
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def cam_weight():
    """Hann window with the caption band (and watermark rows) faded out, so the
    static overlays do not pull the camera estimate towards 'no motion'."""
    wy = np.hanning(CH)[:, None]
    wx = np.hanning(CW)[None, :]
    y = (np.arange(CH) + 0.5) / CH
    fade = np.clip(np.minimum(np.abs(y - 0.68) - 0.07, 1) / 0.03, 0, 1)  # 0 inside 0.61-0.75
    wm = np.clip((np.abs(y - 0.5) - 0.03) / 0.02, 0, 1)                   # watermark rows
    return (wy * wx * (fade * np.maximum(wm, 0.35))[:, None]).astype(np.float32)


CAM_W = cam_weight()
YY, XX = np.mgrid[0:CH, 0:CW].astype(np.float32)
CY, CX = (CH - 1) / 2.0, (CW - 1) / 2.0


def warp(img, k, rot):
    """Zoom by k (k > 1 = push in) and roll by rot degrees about the frame centre."""
    t = np.deg2rad(rot)
    c, s = np.cos(t), np.sin(t)
    dx, dy = (XX - CX) / k, (YY - CY) / k
    sx = CX + c * dx + s * dy
    sy = CY - s * dx + c * dy
    x0 = np.clip(np.floor(sx).astype(np.int32), 0, CW - 2)
    y0 = np.clip(np.floor(sy).astype(np.int32), 0, CH - 2)
    fx = np.clip(sx - x0, 0, 1)
    fy = np.clip(sy - y0, 0, 1)
    out = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
           + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
    inside = (sx >= 0) & (sx <= CW - 1) & (sy >= 0) & (sy <= CH - 1)
    return np.where(inside, out, img.mean())


def prep(img):
    a = img.astype(np.float32)
    return (a - a.mean()) * CAM_W


def phase_corr(fa, b):
    """fa = FFT of the prepared first image. Returns (peak, dy, dx)."""
    fb = np.fft.rfft2(prep(b))
    r = fa * np.conj(fb)
    r /= np.abs(r) + 1e-6
    c = np.fft.irfft2(r, s=(CH, CW))
    i = int(np.argmax(c))
    dy, dx = divmod(i, CW)
    dy = dy - CH if dy > CH // 2 else dy
    dx = dx - CW if dx > CW // 2 else dx
    return float(c.flat[i]), dy, dx


def match_zoom_roll(a, b):
    """Find zoom k and roll r so that warp(a, k, r) best matches b (translation free)."""
    fb = np.fft.rfft2(prep(b))
    def score(k, r):
        return phase_corr(fb, warp(a, k, r))[0]
    best = max(((score(k, 0.0), k) for k in np.exp(np.arange(np.log(0.5), np.log(4.2), 0.03))))
    k = best[1]
    best = max(((score(k, r), r) for r in np.arange(-10, 10.5, 1.0)))
    r = best[1]
    cand = [(score(k * np.exp(dk), r + dr), k * np.exp(dk), r + dr)
            for dk in np.arange(-0.02, 0.021, 0.005) for dr in np.arange(-1, 1.01, 0.25)]
    s, k, r = max(cand)
    return k, r, s


# ---------------------------------------------------------------- pass 1: colour, cuts, camera frames
def analyse_video(path, fps):
    diffs, flash, stats, thumbs, hists, small, motion, trans = [], [], [], [], [], [], [], []
    prev_hist = prev_small = prev_cam = prev_fft = None
    band = (np.arange(CH) / CH > 0.60) & (np.arange(CH) / CH < 0.76)
    for i, f in enumerate(raw_frames(path, f"scale={W}:{H}:flags=area", W, H)):
        L = lab_L(f)
        s = hsv_s(f)
        stats.append((float(s.mean()), float(L.mean()), float(L.std()),
                      float((L > 90).mean()), float((L < 15).mean())))
        flash.append(L.mean() > 92)
        g = f.mean(-1)
        hist = np.concatenate([np.histogram(f[..., k], 32, (0, 256))[0] for k in range(3)]).astype(np.float32)
        hist /= hist.sum()
        hists.append(hist)
        sm = g[::4, ::4]
        cam = g.reshape(CH, H // CH, CW, W // CW).mean((1, 3)) if (H % CH == 0 and W % CW == 0) \
            else g[(np.arange(CH) * H // CH)][:, (np.arange(CW) * W // CW)]
        cam = cam.astype(np.uint8)
        small.append(cam)
        if prev_hist is None:
            diffs.append(0.0)
            motion.append(0.0)
            trans.append((0, 0))
        else:
            hd = 0.5 * np.abs(hist - prev_hist).sum()
            pd = np.abs(sm - prev_small).mean() / 255.0
            diffs.append(float(0.6 * hd + 0.4 * pd * 3))
            d = np.abs(cam.astype(np.int16) - prev_cam.astype(np.int16))[~band]
            motion.append(float(d.mean()))
            _, dy, dx = phase_corr(prev_fft, cam)
            trans.append((dy, dx))
        prev_hist, prev_small, prev_cam = hist, sm, cam
        prev_fft = np.fft.rfft2(prep(cam))
        thumbs.append(f[::2, ::2].copy() if i % max(1, int(round(fps / 6))) == 0 else None)
    return (np.array(diffs), np.array(flash), np.array(stats), thumbs, np.array(hists),
            small, np.array(motion), np.array(trans, dtype=np.float32))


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
            continue  # fast pan / continuous motion, not a cut
        if flash[max(0, i - 2):i + 3].any():
            continue  # into or out of a white flash: effect, not a cut
        if cuts and i - cuts[-1] < min_gap:
            if diffs[i] > diffs[cuts[-1]]:
                cuts[-1] = i
            continue
        cuts.append(i)
    return cuts


def flash_runs(flash):
    runs, start = [], None
    for i, v in enumerate(list(flash) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - start))
            start = None
    return runs


def flash_transitions(flash, hists):
    out = []
    for s0, ln in flash_runs(flash):
        before, after = s0 - 3, s0 + ln + 20
        if before >= 0 and after < len(hists) and 0.5 * np.abs(hists[after] - hists[before]).sum() > 0.22:
            out.append(s0)
    return out


# ---------------------------------------------------------------- camera per shot
def shot_camera(small, trans, a, b, fps):
    """Push %/s, total roll, easing ratio, shake RMS for frames a..b-1."""
    pad = 2 if b - a > 12 else 1
    s0, s1 = a + pad, b - 1 - pad
    out = {"push": None, "roll": None, "ease": None, "shake": 0.0, "crash": False}
    if s1 - s0 < 6:
        return out
    dur = (s1 - s0) / fps
    if dur >= 0.9:
        pts = [s0, s0 + (s1 - s0) // 3, s0 + 2 * (s1 - s0) // 3, s1]
    else:
        pts = [s0, s1]
    ks, rs, rates = [], [], []
    for p, q in zip(pts[:-1], pts[1:]):
        k, r, _ = match_zoom_roll(small[p].astype(np.float32), small[q].astype(np.float32))
        ks.append(k)
        rs.append(r)
        rates.append(np.log(k) / ((q - p) / fps))
    k_tot = float(np.prod(ks))
    out["push"] = (k_tot ** (1.0 / dur) - 1) * 100.0     # % per second (compounded)
    out["total"] = (k_tot - 1) * 100.0                     # % over the shot
    out["roll"] = float(np.sum(rs))
    if len(rates) == 3 and abs(np.mean(rates)) > np.log(1.04):
        outer = (abs(rates[0]) + abs(rates[2])) / 2
        out["ease"] = abs(rates[1]) / max(outer, 1e-4)
    # crash push: >= +40 % inside any 0.5 s window, checked on the thirds
    seg = (pts[1] - pts[0]) / fps
    out["crash"] = any(k >= 1.4 for k in ks) and seg <= 0.6 or (k_tot >= 1.4 and dur <= 0.6)
    # shake: high-frequency jitter of the frame-to-frame translation
    t = trans[a + 1:b]
    if len(t) >= 9:
        hp = t - np.stack([np.convolve(t[:, j], np.ones(9) / 9, mode="same") for j in range(2)], 1)
        out["shake"] = float(np.sqrt((hp[4:-4] ** 2).sum(1).mean())) * (1080 / CW)  # in 1080-wide px
    return out


def runs_around(occ, centre, max_gap):
    """Span of occupied indices reachable from the one nearest `centre` with gaps <= max_gap."""
    idx = np.nonzero(occ)[0]
    if not len(idx):
        return None
    k = int(np.argmin(np.abs(idx - centre)))
    lo = hi = k
    while lo > 0 and idx[lo] - idx[lo - 1] <= max_gap:
        lo -= 1
    while hi < len(idx) - 1 and idx[hi + 1] - idx[hi] <= max_gap:
        hi += 1
    return idx[lo], idx[hi] + 1


def centred_word(mask):
    """Keep only the cluster that forms a centred caption word (x = 0.50)."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    cols = runs_around(mask.sum(0) >= 2, w / 2, 14)
    if cols is None:
        return out
    x0, x1 = cols
    if abs((x0 + x1) / 2 - w / 2) > 0.05 * w or x0 > w / 2 or x1 < w / 2:
        return out   # not centred: background, not a caption
    rows = runs_around(mask[:, x0:x1].sum(1) >= 2, h * (0.678 - CAP_Y0) / (CAP_Y1 - CAP_Y0), 4)
    if rows is None:
        return out
    y0, y1 = rows
    out[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    return out


# ---------------------------------------------------------------- pass 2: captions + watermark band
def analyse_band(path, n_est):
    bw, bh = 1080 // BAND_SCALE, (BAND_Y1 - BAND_Y0) // BAND_SCALE
    vf = f"scale=1080:1920,crop=1080:{BAND_Y1 - BAND_Y0}:0:{BAND_Y0},scale={bw}:{bh}:flags=area"
    r0 = int((CAP_Y0 * 1920 - BAND_Y0) / BAND_SCALE)
    r1 = int((CAP_Y1 * 1920 - BAND_Y0) / BAND_SCALE)
    wm_rows = slice(0, (1160 - BAND_Y0) // BAND_SCALE)
    sums = [np.zeros((wm_rows.stop, bw)), np.zeros((wm_rows.stop, bw)), np.zeros((wm_rows.stop, bw))]
    counts = [0, 0, 0]
    cap = []   # per frame: (present, white px, coloured px, centre y frac, height px)
    swaps = []
    state = {"prev_mask": None}

    def caption_frame(j, before, cur, after):
        # Caption pixels: white (or saturated) fill touching a dark outline, AND static
        # against the previous or the next frame (captions hold still, the camera never does).
        mx, mn = cur.max(-1), cur.min(-1)
        d0 = mx < 60
        thick = dilate(~dilate(~d0, 2), 2)          # opening: dark areas wider than ~10 px
        dark = dilate(d0 & ~thick, 2)               # thin dark = caption outline / shadow
        still = (np.abs(cur - before).max(-1) < 10) | (np.abs(cur - after).max(-1) < 10)
        white = (mn > 215) & dark & still
        col = (mx > 150) & ((mx - mn) > 0.5 * mx) & dark & still
        mask = centred_word(white | col)
        white &= mask
        col &= mask
        nw, nc = int(white.sum()), int(col.sum())
        present = (nw + nc) > 60
        if present:
            ys = np.nonzero(mask)[0]
            cy = (BAND_Y0 + (r0 + np.median(ys)) * BAND_SCALE) / 1920
            hgt = (np.percentile(ys, 98) - np.percentile(ys, 2) + 1) * BAND_SCALE
        else:
            cy, hgt = None, None
        cap.append((present, nw, nc, cy, hgt))
        pm = state["prev_mask"]
        if pm is not None:
            pp, cp = pm.sum(), mask.sum()
            if (pp > 60) != (cp > 60):
                swaps.append(j)
            elif pp > 60 and cp > 60 and np.logical_xor(pm, mask).sum() / max(pp, cp) > 0.6:
                swaps.append(j)
        state["prev_mask"] = mask

    win = []
    i = -1
    for i, f in enumerate(raw_frames(path, vf, bw, bh)):
        g = f.mean(-1)
        third = min(2, i * 3 // max(1, n_est))
        sums[third] += g[wm_rows]
        counts[third] += 1
        win.append(f[r0:r1].astype(np.int16))
        if len(win) == 2 and i == 1:
            caption_frame(0, win[0], win[0], win[1])
        if len(win) == 3:
            caption_frame(i - 1, win[0], win[1], win[2])
            win.pop(0)
    if i == 0:
        caption_frame(0, win[0], win[0], win[0])
    elif win:
        caption_frame(i, win[-2], win[-1], win[-1])
    means = [s / max(1, c) for s, c in zip(sums, counts)]
    return cap, swaps, means


def watermark_check(means, png):
    """Look for a static overlay in the time-averaged picture around the frame centre."""
    res = {}
    x0, y0, x1, y1 = [v // BAND_SCALE for v in WM_BOX]
    y0 -= BAND_Y0 // BAND_SCALE
    y1 -= BAND_Y0 // BAND_SCALE
    hps = [m - box_blur(m, 4) for m in means]
    ratios = []
    for hp in hps:
        e = np.abs(hp)
        inside = e[y0:y1, x0:x1].mean()
        ref = np.concatenate([e[:, :x0 - 20].ravel(), e[:, x1 + 20:].ravel()]).mean()
        ratios.append(inside / max(ref, 1e-6))
    res["ratios"] = ratios
    if png:
        p = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", png],
                           capture_output=True, text=True, check=True)
        s = json.loads(p.stdout)["streams"][0]
        pw, ph = int(s["width"]), int(s["height"])
        rgba = next(raw_frames(png, "null", pw, ph, "rgba")).astype(np.float64)
        res["png_size"] = (pw, ph)
        a = rgba[..., 3] / 255.0
        res["max_alpha"] = int(rgba[..., 3].max())
        if (pw, ph) == (1080, 1920):
            ys, xs = np.nonzero(a > 0.01)
            res["png_centre"] = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2) if len(xs) else None
            lum = rgba[..., :3].mean(-1)
            tpl = (a * (lum - 128.0))[BAND_Y0:BAND_Y0 + means[0].shape[0] * BAND_SCALE]
            tpl = tpl.reshape(-1, BAND_SCALE, tpl.shape[1] // BAND_SCALE, BAND_SCALE).mean((1, 3))
            tpl = tpl - box_blur(tpl, 4)
            m = 10
            t = tpl[y0 - m:y1 + m, x0 - m:x1 + m]
            offs = []
            for hp in hps:
                best = (-2.0, 0, 0)
                for dy in range(-8, 9):
                    for dx in range(-8, 9):
                        h = hp[y0 - m + dy:y1 + m + dy, x0 - m + dx:x1 + m + dx]
                        if h.shape != t.shape:
                            continue
                        ncc = ((h - h.mean()) * (t - t.mean())).sum() / (h.std() * t.std() * h.size + 1e-9)
                        best = max(best, (ncc, dy * BAND_SCALE, dx * BAND_SCALE))
                offs.append(best)
            res["match"] = offs
    else:
        # without the PNG: the three thirds must line up with each other (overlay never moves)
        a_ = hps[0][y0:y1, x0:x1]
        best = (-2.0, 0, 0)
        for dy in range(-6, 7):
            for dx in range(-6, 7):
                h = hps[2][y0 + dy:y1 + dy, x0 + dx:x1 + dx]
                if h.shape != a_.shape:
                    continue
                ncc = ((h - h.mean()) * (a_ - a_.mean())).sum() / (h.std() * a_.std() * h.size + 1e-9)
                best = max(best, (ncc, dy * BAND_SCALE, dx * BAND_SCALE))
        res["thirds"] = best
    return res


# ---------------------------------------------------------------- audio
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


def momentary(path):
    """Momentary loudness (400 ms window) every 100 ms, in LUFS."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af",
                        "aresample=48000,asetnsamples=n=4800:p=0,ebur128=metadata=1,"
                        "ametadata=mode=print:key=lavfi.r128.M:file=-", "-f", "null", "-"],
                       capture_output=True, text=True)
    vals = [float(v) if v not in ("-inf", "nan") else -120.0
            for v in re.findall(r"lavfi\.r128\.M=(-?[\w.]+)", r.stdout)]
    return np.array(vals)


def window_peaks(path):
    """Sample peak per 100 ms window, in dBFS."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "48000",
                        "-f", "f32le", "-"], capture_output=True)
    x = np.abs(np.frombuffer(r.stdout, np.float32))
    n = len(x) // 4800
    pk = x[:n * 4800].reshape(n, 4800).max(1)
    return 20 * np.log10(np.maximum(pk, 1e-9))


def stem_check(voice, other, name):
    lines = []
    vm, om = momentary(voice), momentary(other)
    vp, op = window_peaks(voice), window_peaks(other)
    n = min(len(vm), len(om))
    vm, om = vm[:n], om[:n]
    active = vm[vm > -60]
    if not len(active):
        return ["[FAIL] voice stem looks silent"]
    speaking = vm > max(-40.0, np.median(active) - 10)
    bad = np.nonzero(speaking & (om > vm - 4))[0]
    lines.append(line(not len(bad), f"{name}: {len(bad)} x 100 ms windows within 4 LU of the voice while it speaks"
                      + (": " + ", ".join(f"{i / 10:.1f}s ({om[i] - vm[i]:+.1f} LU)" for i in group_times(bad)[:12]) if len(bad) else "")))
    m = min(len(vp), len(op))
    sp = vp[:m][speaking[:m]] if speaking[:m].any() else vp[:m]
    typical = float(np.median(sp))
    badp = np.nonzero(op[:m] > typical - 3)[0]
    lines.append(line(not len(badp), f"{name}: {len(badp)} windows peak within 3 dB of the voice's typical speech peak "
                      f"({typical:.1f} dBFS)" + (": " + ", ".join(f"{i / 10:.1f}s ({op[i]:.1f} dBFS)" for i in group_times(badp)[:12]) if len(badp) else "")))
    return lines


def group_times(idx):
    """First index of each run of consecutive indices."""
    out, last = [], -10
    for i in idx:
        if i - last > 1:
            out.append(i)
        last = i
    return out


# ---------------------------------------------------------------- report
def contact_sheet(thumbs, shots, out_png):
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


def info(text):
    return f"[INFO] {text}"


def pct(x):
    return f"{x * 100:.0f} %"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--night", action="store_true", help="night/space L* band (32-37)")
    ap.add_argument("--test", action="store_true", help="short test render: skip the length line")
    ap.add_argument("--watermark", help="the watermark PNG (full-frame 1080x1920 overlay)")
    ap.add_argument("--voice", help="untouched narration stem")
    ap.add_argument("--sfx", help="SFX stem (as mixed, after ducking)")
    ap.add_argument("--music", help="music stem (as mixed, after ducking)")
    ap.add_argument("--out", help="report folder (default: <video>_v5check next to the video)")
    a = ap.parse_args()
    out = a.out or os.path.splitext(a.video)[0] + "_v5check"
    os.makedirs(out, exist_ok=True)

    w, h, fps, dur, has_audio = probe(a.video)
    print("pass 1/2: colour, cuts, camera ...", file=sys.stderr)
    diffs, flash, st, thumbs, hists, small, motion, trans = analyse_video(a.video, fps)
    n = len(diffs)
    hard = find_cuts(diffs, flash, fps)
    via_flash = flash_transitions(flash, hists)
    cuts = sorted(hard + via_flash)
    bounds = [0] + cuts + [n]
    shots = [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]
    lens = np.array([(b - a_) / fps for a_, b in shots])
    sat, Lm, Ls, clip, deep = st.mean(0)

    print("pass 2/2: captions, watermark ...", file=sys.stderr)
    cap, swaps, means = analyse_band(a.video, n)
    print("camera per shot ...", file=sys.stderr)
    cams = [shot_camera(small, trans, s0, s1, fps) for s0, s1 in shots]

    rep = [f"v5 check: {a.video}", ""]
    fails = []

    def add(ok, text):
        rep.append(line(ok, text))
        if not ok:
            fails.append(text)

    rep.append("1  FORMAT")
    add((w, h) == (1080, 1920), f"size {w}x{h} (target 1080x1920)")
    add(abs(fps - 60) < 0.5, f"fps {fps:.2f} (target 60)")
    if a.test:
        rep.append(info(f"length {dur:.1f} s (test render, not graded)"))
    elif 130 <= dur <= 160:
        add(True, f"length {dur:.1f} s (target 130-160 s)")
    else:
        add(110 <= dur <= 175, f"length {dur:.1f} s (target 130-160 s; 110-175 s acceptable)")
    rep.append("")

    rep.append("2  CUTS (candidates - verify each on contact_sheet.png)")
    cpm = len(cuts) / (dur / 60) if dur else 0
    add(36 <= cpm <= 40, f"{len(cuts)} cuts, {cpm:.1f} per min (target 36-40)")
    add(1.3 <= np.median(lens) <= 1.6, f"median shot {np.median(lens):.2f} s (target 1.3-1.6)")
    add(np.percentile(lens, 10) >= 0.6, f"p10 {np.percentile(lens, 10):.2f} s (target >= 0.6)")
    add(np.percentile(lens, 90) <= 2.6, f"p90 {np.percentile(lens, 90):.2f} s (target <= 2.6)")
    add(lens.max() <= 4.7, f"longest {lens.max():.2f} s (target <= 4.7)")
    rep.append("")

    rep.append("3  TRANSITIONS")
    hard_share = len(hard) / len(cuts) if cuts else 1.0
    add(hard_share >= 0.95, f"{len(hard)} hard cuts, {len(via_flash)} via white flash = {pct(hard_share)} hard (target >= 95 %)")
    fr = flash_runs(flash)
    for s0, ln in fr:
        add(12 <= ln <= 14, f"white flash at {s0 / fps:.2f} s, {ln} white frames (target 12-14)")
    if not fr:
        rep.append(info("no white flashes"))
    rep.append(info("opening transition (new for this episode, real camera move): check shot 1 by eye"))
    rep.append("")

    rep.append("4-6  CAPTIONS (estimated from the y 0.62-0.74 band)")
    present = np.array([c[0] for c in cap])
    add(present.mean() >= 0.99, f"caption on {present.mean() * 100:.1f} % of frames (target >= 99 %)")
    gaps = flash_runs(~present)
    long_gaps = [(s, l) for s, l in gaps if l >= 3]
    if long_gaps:
        rep.append("       gaps: " + ", ".join(f"{s / fps:.2f}s ({l} fr)" for s, l in long_gaps[:12]))
    segs = 1 + len(swaps)
    on_time = present.sum() / fps
    wps = segs / on_time if on_time else 0
    add(4.0 <= wps <= 4.4, f"{segs} caption words, {wps:.2f} per second on screen (target 4.0-4.4)")
    ys = np.array([c[3] for c in cap if c[3] is not None])
    if len(ys):
        add(abs(np.median(ys) - 0.678) <= 0.01, f"caption centre y {np.median(ys):.3f} (target 0.678 +- 0.01)")
        hs = np.array([c[4] for c in cap if c[4] is not None])
        rep.append(info(f"word-box height median {np.median(hs):.0f} px, p10 {np.percentile(hs, 10):.0f}, p90 {np.percentile(hs, 90):.0f} "
                        "(refs: 50 x-height only, 66 with ascender/descender, 82 both)"))
    coloured = np.array([c[1] < 60 and c[2] > 60 for c in cap])
    add(coloured.mean() < 0.01, f"coloured caption words on {coloured.mean() * 100:.1f} % of frames "
        "(target none, unless this is a flagged caption-test episode)")
    sw = np.array(swaps)
    near = [c for c in cuts if len(sw) and np.min(np.abs(sw - c)) <= 2]
    share = len(near) / len(cuts) if cuts else 0
    add(share >= 0.5, f"{len(near)} of {len(cuts)} cuts within +-2 frames of a caption change = {pct(share)} (target >= 50 %)")
    rep.append("")

    rep.append("7  CAMERA (estimated per shot; check FAILs by eye)")
    measured = [c for c in cams if c["push"] is not None]
    if measured:
        pushes = [c for c in measured if c["push"] >= 2.0]
        pulls = [c for c in measured if c["push"] <= -2.0]
        still = [c for c in measured if abs(c["push"]) < 2.0 and abs(c["roll"]) < 1.0]
        nm = len(measured)
        add(0.75 <= len(pushes) / nm <= 0.85, f"push-ins {len(pushes)}/{nm} = {pct(len(pushes) / nm)} (target 75-85 %)")
        if pushes:
            pr = np.array([c["push"] for c in pushes if not c["crash"]] or [0])
            add(8 <= np.median(pr) <= 21, f"median push speed {np.median(pr):.1f} %/s (target 8-21, refs 12.7)")
        rep.append(info(f"pull-outs {len(pulls)}/{nm} = {pct(len(pulls) / nm)} (refs about 12 %)"))
        add(len(still) / nm <= 0.10, f"near-still shots {len(still)}/{nm} = {pct(len(still) / nm)} (target <= 10 %, none locked off)")
        rolls = [c for c in measured if abs(c["roll"]) >= 1.5]
        rep.append(info(f"dutch roll >= 1.5 deg on {len(rolls)}/{nm} = {pct(len(rolls) / nm)} (target about 1/3, 2-5 deg)"))
        eased = [k for k, c in enumerate(cams, 1) if c["ease"] is not None and c["ease"] > 1.6]
        add(not eased, f"{len(eased)} shots look eased (middle third much faster than the ends; target constant speed)"
            + (": shots " + ", ".join(map(str, eased[:20])) if eased else ""))
        crash = [k for k, c in enumerate(cams, 1) if c["crash"]]
        rep.append(info(f"{len(crash)} crash pushes (story beats only)" + (": shots " + ", ".join(map(str, crash)) if crash else "")))
    shaky = [k for k, c in enumerate(cams, 1) if c["shake"] > 6.0]
    sh = len(shaky) / len(cams) if cams else 0
    add(sh <= 0.30, f"shake on {len(shaky)}/{len(cams)} shots = {pct(sh)} (target 15-20 %, <= 30 %; impacts only)")
    rep.append("")

    rep.append("8/9  COLOUR AND LIGHT")
    per = [st[s0:s1].mean(0) for s0, s1 in shots]
    bad_sat = [k for k, m in enumerate(per, 1) if not 0.54 <= m[0] <= 0.63]
    bad_clip = [k for k, m in enumerate(per, 1) if m[3] > 0.015]
    add(0.54 <= sat <= 0.63, f"mean saturation {sat:.3f} (target 0.54-0.63)")
    add(not bad_sat, f"saturation out of band in {len(bad_sat)}/{len(shots)} shots" + (": " + ", ".join(map(str, bad_sat[:25])) if bad_sat else ""))
    add(not bad_clip, f"clipping > 1.5 % in {len(bad_clip)}/{len(shots)} shots" + (": " + ", ".join(map(str, bad_clip[:25])) if bad_clip else ""))
    band = (32, 37) if a.night else (45, 51)
    add(band[0] <= Lm <= band[1], f"mean L* {Lm:.1f} (target {band[0]}-{band[1]}, {'night' if a.night else 'day'})")
    add(20 <= Ls <= 24.5, f"L* std {Ls:.1f} (target 20-24.5)")
    rep.append(info(f"deep shadow (L*<15) {deep * 100:.1f} % (day 5-16 %, night 34-40 %)"))
    rep.append("")

    rep.append("10  AUDIO")
    if has_audio:
        lufs, lra, tp, sil = audio_stats(a.video)
        add(lufs is not None and -16 <= lufs <= -14, f"loudness {lufs} LUFS (target -14 to -16)")
        add(lra is not None and lra <= 3.5, f"LRA {lra} LU (target <= 3.5)")
        add(tp is not None and tp <= -1.0, f"true peak {tp} dBTP (target <= -1.0)")
        add(not sil, f"{len(sil)} silences >= 0.25 s (an approved take may keep pauses, but cover them with music/SFX)"
            + (": " + ", ".join(f"{e - d:.2f}s ({d:.2f}s)" for e, d in sil[:10]) if sil else ""))
    else:
        add(False, "no audio stream")
    if a.voice and (a.sfx or a.music):
        for stem, name in ((a.sfx, "SFX"), (a.music, "music")):
            if stem:
                for l_ in stem_check(a.voice, stem, name):
                    rep.append(l_)
                    if l_.startswith("[FAIL]"):
                        fails.append(l_[7:])
    else:
        rep.append(info("SFX-under-voice not checked: pass --voice and --sfx (and --music) stems"))
    rep.append("")

    rep.append("12  MOTION (changed frames per second, caption band ignored)")
    cps = []
    for s0, s1 in shots:
        m = motion[s0 + 1:s1]
        cps.append((m > 0.25).sum() / max(1e-6, (s1 - s0 - 1) / fps) if s1 - s0 > 2 else fps)
    low = [k for k, v in enumerate(cps, 1) if v < 50]
    add(not low, f"{len(low)} shots under 50 changed frames/s" + (": " + ", ".join(f"{k} ({cps[k - 1]:.0f})" for k in low[:20]) if low else ""))
    rep.append("")

    rep.append("15  WATERMARK")
    wm = watermark_check(means, a.watermark)
    r = wm["ratios"]
    rep.append(info(f"static detail at the centre vs the rest of the band: {', '.join(f'{x:.2f}' for x in r)} "
                    "(start/middle/end thirds; well above 1.5 usually means an overlay is there)"))
    if "match" in wm:
        add(wm.get("png_size") == (1080, 1920), f"PNG size {wm.get('png_size')} (target full-frame 1080x1920)")
        add(wm["max_alpha"] <= 30, f"PNG max alpha {wm['max_alpha']}/255 (target about 26 = 10 %)")
        if wm.get("png_centre"):
            cx, cy = wm["png_centre"]
            add(abs(cx - 540) <= 4 and abs(cy - 960) <= 4, f"PNG centre ({cx:.0f}, {cy:.0f}) (target 540, 960)")
        for name, (ncc, dy, dx) in zip(("start", "middle", "end"), wm["match"]):
            add(ncc >= 0.3 and dy == 0 and dx == 0, f"{name} third: match {ncc:.2f} at offset ({dx:+d}, {dy:+d}) px (target >= 0.3 at 0,0)")
    elif "thirds" in wm:
        ncc, dy, dx = wm["thirds"]
        add(ncc >= 0.3 and dy == 0 and dx == 0, f"same static centre detail in the start and end thirds: match {ncc:.2f} "
            f"at offset ({dx:+d}, {dy:+d}) px (target >= 0.3 at 0,0). Weak test: pass --watermark for the real one")
    rep.append("")

    rep.append("PER SHOT  (shot  start-end s  len  sat  L*  clip%  push%/s  roll  shake  chg/s)")
    for k, ((s0, s1), c, v) in enumerate(zip(shots, cams, cps), 1):
        m = st[s0:s1].mean(0)
        flag = "  <- sat low" if m[0] < 0.54 else ("  <- sat high" if m[0] > 0.63 else "")
        flag += "  <- clipping" if m[3] > 0.015 else ""
        flag += "  <- still" if c["push"] is not None and abs(c["push"]) < 2 and abs(c["roll"]) < 1 else ""
        flag += "  <- eased" if c["ease"] is not None and c["ease"] > 1.6 else ""
        flag += "  <- crash" if c["crash"] else ""
        flag += "  <- low motion" if v < 50 else ""
        push = f"{c['push']:+6.1f}" if c["push"] is not None else "     -"
        roll = f"{c['roll']:+5.1f}" if c["roll"] is not None else "    -"
        rep.append(f"  {k:3d}  {s0 / fps:6.2f}-{s1 / fps:6.2f}  {(s1 - s0) / fps:4.2f}  {m[0]:.3f}  {m[1]:5.1f}  {m[3] * 100:5.2f}"
                   f"  {push}  {roll}  {c['shake']:5.1f}  {v:4.0f}{flag}")
    rep.append("")
    rep.append(f"SUMMARY: {len(fails)} FAIL lines.")
    rep.append("Not measured: opening transition, script and story (11, 14), clipping/hair/physics (12),")
    rep.append("phone-size readability (13), SFX cue sense (watch it). Check those by eye.")

    text = "\n".join(rep)
    with open(os.path.join(out, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    contact_sheet(thumbs, shots, os.path.join(out, "contact_sheet.png"))
    print(text)
    print(f"\nWrote {out}/report.txt and {out}/contact_sheet.png")


if __name__ == "__main__":
    sys.exit(main())
