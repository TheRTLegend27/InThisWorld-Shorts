# tools

## check_v4.py — grade a render against the roblox-v4 targets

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
