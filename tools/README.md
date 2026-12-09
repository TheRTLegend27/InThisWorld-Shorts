# tools

## check_v5.py: grade a render against the roblox-v5 targets

```powershell
python tools\check_v5.py "Documents\Roblox in this town\<episode>\edit\final.mp4" --watermark "Documents\Roblox in this town\branding\watermark_AreTeeStories_1080x1920.png" --voice edit\voice.wav --sfx edit\sfx_stem.wav --music edit\music_stem.wav
```

- `--test`: a 15 s test render, so the length line isn't graded.
- `--night`: night/space stories (L* band 32–37 instead of 45–51).
- `--watermark`: the full-frame watermark PNG. Without it, the watermark check is only a weak "something static sits in the middle" test.
- `--voice` + `--sfx` / `--music`: the stems as mixed (voice untouched, SFX and music after ducking). Without them, the SFX-under-voice rule isn't checked.

Needs Python 3.9+ with `numpy` (`pip install numpy`) and `ffmpeg`/`ffprobe` on PATH. Nothing else. A 2.5-minute short takes a few minutes.

Writes `<video>_v5check\report.txt` and `<video>_v5check\contact_sheet.png` next to the video. The report ends with a FAIL count.

What it checks (v5 target numbers in brackets):

| v5 target | What's measured |
|---|---|
| 1 format | size, fps, length (130–160 s; 110–175 s acceptable) |
| 2 cuts | candidate cuts/min, median / p10 / p90 / longest shot |
| 3 transitions | hard cuts vs white-flash cuts, flash length (12–14 frames) |
| 4 | share of cuts within ±2 frames of a caption word change (≥ 50 %) |
| 5 | caption on screen (≥ 99 % of frames), words per second (4.0–4.4) |
| 6 | caption centre y (0.678 ± 0.01), word-box height, coloured words (none) |
| 7 camera, per shot | push-in share (75–85 %) and median speed (8–21 %/s), pull-outs, near-still shots (≤ 10 %), dutch roll share, eased moves (none), crash pushes, shake share (≤ 30 %) |
| 8 | saturation 0.54–0.63 and clipping ≤ 1.5 % in **every shot** |
| 9 | mean L* and L* std |
| 10 audio | LUFS, LRA, true peak, silences ≥ 0.25 s; with stems: SFX and music ≥ 4 LU under the voice while it speaks, peaks ≥ 3 dB under its typical speech peak (lists the times of every hit that breaks it) |
| 12 motion | changed frames per second in every shot (≥ 50) |
| 15 watermark | present, in the exact middle, never moving (start / middle / end of the video each matched against the PNG), PNG opacity about 10 % |

Plus a per-shot table (length, saturation, L*, clipping, push %/s, roll, shake, changed frames/s) with flags.

**Treat the numbers as estimates.**
- Cuts are **candidates**: check each one on the contact sheet, because v5 counts only verified cuts.
- Camera, caption and watermark numbers are measured from the picture. Check any FAIL by eye before changing the edit.
- Push speed is measured as a zoom of the whole frame. A real dolly also has parallax, so expect a few %/s of error.
- The caption detector looks for a white word with a thin dark outline, centred at x = 0.50, that holds still while the camera moves. A heavily stylised font could fool it.

It was tested on a synthetic 15 s clip with known moves: 12 %/s push → measured 12.0; 4° roll → 3.8°; pull-out −12 → −11.9; eased shot, still shot, shaky shot, a too-loud SFX hit, and a missing or moving watermark were all caught. Caption words: 66 found, 65 real. It hasn't been run on a real episode yet.

Not checked here: the opening transition, script and story (11, 14), clipping, hair and physics (12), phone-size readability (13), and whether each SFX cue makes sense. Check those by eye.

## check_v4.py: the older v4 checker

Kept for comparison with earlier reports. Use `check_v5.py` for new episodes.

```powershell
python tools\check_v4.py "Documents\Roblox in this town\nightmare-bakery\edit\test15.mp4"
```

Add `--night` for night/space stories (L* band 32–37 instead of 45–51).

Needs Python 3.9+ with `numpy` (`pip install numpy`) and `ffmpeg`/`ffprobe` on PATH.

Writes `<video>_v4check\report.txt` and `<video>_v4check\contact_sheet.png` next to the video.

It checks:

- format (size, fps, length)
- cuts per minute and shot lengths
- hard cuts vs white-flash transitions, and flash length
- mean saturation, clipped highlights, L* brightness and contrast
- loudness, LRA, true peak, and silences ≥ 0.25 s
- a per-shot table that flags low or high saturation and clipping. Use it to confirm the shot 2–3 colour fix and the shot 5/8 highlight fix.

The cuts it finds are **candidates**. Verify each one on the contact sheet, because v4 counts only verified cuts.

The length line fails on a 15 s test render. That's expected.

It does not measure captions, push-ins and shake, the script, or the USER rules (targets 4–7, 11, 12). Check those by eye.
