#!/usr/bin/env python3
"""
Video preparation utility for fitness pose analysis:
- probe: inspect video metadata, rotation, size, and whether transcoding is needed (>95 MB)
- transcode: downscale 4K phone videos to 720p H.264 (<100 MB) and bake in rotation (native ffmpeg or WSL fallback)
- sheet: extract cropped sub-second contact sheets with crisp timestamp overlays (PyAV + PIL)
- grid: extract cropped keyframes + 50px cyan/yellow coordinate grid PNGs for anatomical landmark inspection
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def win_to_wsl_path(p: str) -> str:
    p_abs = os.path.abspath(p)
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p_abs)
    if not m:
        return p_abs.replace("\\", "/")
    drive = m.group(1).lower()
    rest = m.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def find_font(size: int, bold: bool = True):
    from PIL import ImageFont

    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\msjhbd.ttc" if bold else r"C:\Windows\Fonts\msjh.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def parse_crop(crop_str: str | None, W: int, H: int) -> tuple[int, int, int, int]:
    if not crop_str:
        return (0, 0, W, H)
    vals = [float(x.strip()) for x in crop_str.split(",")]
    if len(vals) != 4:
        raise ValueError("--crop must have 4 comma-separated values: x0,y0,x1,y1")
    if all(0.0 <= v <= 1.0 for v in vals):
        x0, y0, x1, y1 = int(round(vals[0] * W)), int(round(vals[1] * H)), int(round(vals[2] * W)), int(round(vals[3] * H))
    else:
        x0, y0, x1, y1 = [int(round(v)) for v in vals]
    x0 = max(0, min(W - 1, x0))
    y0 = max(0, min(H - 1, y0))
    x1 = max(x0 + 1, min(W, x1))
    y1 = max(y0 + 1, min(H, y1))
    return (x0, y0, x1, y1)


def get_ffprobe_rotation(vstream: dict) -> int:
    """Clockwise display rotation (0/90/180/270) from an ffprobe video stream dict."""
    tag = vstream.get("tags", {}).get("rotate")
    if tag is not None:
        return int(round(float(tag))) % 360
    for sd in vstream.get("side_data_list", []):
        if sd.get("rotation") is not None:
            # Display Matrix angles are counter-clockwise; the legacy "rotate" tag is clockwise
            return int(round(-float(sd["rotation"]))) % 360
    return 0


def get_rotation(path: str) -> int:
    """Clockwise rotation (0/90/180/270) needed to display the video upright.

    Current PyAV / FFmpeg no longer expose the "rotate" tag or stream side data, so the
    Display Matrix is read from the first decoded frame (`frame.rotation`), then ffprobe.
    """
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        tag = (stream.metadata or {}).get("rotate")
        if tag is not None:
            return int(round(float(tag))) % 360
        frame = next(container.decode(video=0), None)
        ccw = getattr(frame, "rotation", None)
    if ccw is not None:
        return int(round(-float(ccw))) % 360
    try:
        return get_ffprobe_rotation(ffprobe_video_stream(path)[0])
    except Exception:
        print("WARNING: could not read rotation metadata; pass --force-portrait if frames come out sideways.", file=sys.stderr)
        return 0


def apply_rotation(img, rot: int, force_portrait: bool = False):
    # FFmpeg/QuickTime rotate=90 means display clockwise 90 deg -> PIL rotate(-90)
    if rot == 90:
        return img.rotate(-90, expand=True)
    if rot == 270:
        return img.rotate(90, expand=True)
    if rot == 180:
        return img.rotate(180, expand=True)
    if force_portrait and img.width > img.height:
        return img.rotate(-90, expand=True)
    return img


def probe_video_pyav(path: str) -> dict:
    import av

    size_bytes = os.path.getsize(path)
    container = av.open(path)
    stream = container.streams.video[0]
    w = stream.width
    h = stream.height
    rot = get_rotation(path)
    disp_w, disp_h = (h, w) if rot in (90, 270) else (w, h)
    fps = float(stream.average_rate) if stream.average_rate else 30.0
    if stream.duration is not None and stream.time_base is not None:
        dur = float(stream.duration * stream.time_base)
    elif container.duration is not None:
        dur = float(container.duration / 1_000_000.0)
    else:
        dur = 0.0
    nb_frames = int(stream.frames) if stream.frames else int(round(dur * fps))
    codec = stream.codec_context.name if stream.codec_context else "unknown"
    container.close()
    size_mb = round(size_bytes / (1024 * 1024), 2)
    return {
        "path": os.path.abspath(path),
        "codec": codec,
        "coded_width": w,
        "coded_height": h,
        "rotation_deg": rot,
        "display_width": disp_w,
        "display_height": disp_h,
        "fps": round(fps, 3),
        "duration_sec": round(dur, 3),
        "frames": nb_frames,
        "size_bytes": size_bytes,
        "size_mb": size_mb,
        "needs_transcode_for_read_file": size_mb > 95.0,
    }


def ffprobe_video_stream(path: str) -> tuple[dict, dict]:
    """Return (video stream dict, format dict) from native or WSL ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        cmd = [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", path]
    else:
        cmd = ["wsl", "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", win_to_wsl_path(path)]
    info = json.loads(subprocess.check_output(cmd, text=True, encoding="utf-8"))
    return next(s for s in info["streams"] if s.get("codec_type") == "video"), info["format"]


def probe_video_ffprobe(path: str) -> dict:
    vstream, fmt = ffprobe_video_stream(path)
    w, h = int(vstream["width"]), int(vstream["height"])
    rot = get_ffprobe_rotation(vstream)
    disp_w, disp_h = (h, w) if rot in (90, 270) else (w, h)
    rate_str = vstream.get("avg_frame_rate", "30/1")
    num, den = (rate_str.split("/") + ["1"])[:2]
    fps = float(num) / max(1.0, float(den))
    dur = float(fmt.get("duration", 0.0))
    size_bytes = int(fmt.get("size", os.path.getsize(path)))
    size_mb = round(size_bytes / (1024 * 1024), 2)
    return {
        "path": os.path.abspath(path),
        "codec": vstream.get("codec_name", "unknown"),
        "coded_width": w,
        "coded_height": h,
        "rotation_deg": rot,
        "display_width": disp_w,
        "display_height": disp_h,
        "fps": round(fps, 3),
        "duration_sec": round(dur, 3),
        "frames": int(vstream.get("nb_frames", round(dur * fps))),
        "size_bytes": size_bytes,
        "size_mb": size_mb,
        "needs_transcode_for_read_file": size_mb > 95.0,
    }


def cmd_probe(args):
    try:
        info = probe_video_pyav(args.input)
    except Exception:
        info = probe_video_ffprobe(args.input)
    print(json.dumps(info, ensure_ascii=False, indent=2))


def cmd_transcode(args):
    in_abs = os.path.abspath(args.input)
    out_abs = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_abs) or ".", exist_ok=True)

    ffmpeg = None if args.force_wsl else shutil.which("ffmpeg")
    use_wsl = ffmpeg is None
    if use_wsl:
        in_arg = win_to_wsl_path(in_abs)
        out_arg = win_to_wsl_path(out_abs)
        cmd = ["wsl", "ffmpeg"]
    else:
        in_arg = in_abs
        out_arg = out_abs
        cmd = [ffmpeg]

    cmd += ["-y"]
    if args.start is not None:
        cmd += ["-ss", f"{args.start:.3f}"]
    if args.end is not None:
        if args.start is not None:
            cmd += ["-t", f"{max(0.1, args.end - args.start):.3f}"]
        else:
            cmd += ["-to", f"{args.end:.3f}"]
    cmd += [
        "-i", in_arg,
        "-vf", f"scale={args.width}:-2",
        "-r", str(args.fps),
        "-c:v", "libx264",
        "-preset", args.preset,
        "-crf", str(args.crf),
        "-pix_fmt", "yuv420p",
    ]
    if args.no_audio:
        cmd += ["-an"]
    else:
        cmd += ["-c:a", "aac", "-b:a", "96k"]
    cmd += ["-movflags", "+faststart", "-loglevel", "warning", out_arg]

    print(f"Running ({'WSL' if use_wsl else 'native'} ffmpeg): {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    try:
        info = probe_video_pyav(out_abs)
    except Exception:
        info = probe_video_ffprobe(out_abs)
    print(json.dumps(info, ensure_ascii=False, indent=2))


def grab_frame_pyav(path: str, target_sec: float, force_portrait: bool = False):
    import av

    container = av.open(path)
    stream = container.streams.video[0]
    rot = get_rotation(path)
    tb = float(stream.time_base)
    seek_pts = int(max(0.0, target_sec - 1.5) / tb)
    try:
        container.seek(seek_pts, stream=stream)
    except Exception:
        pass
    best = None
    best_diff = 1e9
    best_t = target_sec
    for frame in container.decode(video=0):
        t = float(frame.pts * stream.time_base) if frame.pts is not None else 0.0
        diff = abs(t - target_sec)
        if diff < best_diff:
            best_diff = diff
            best = frame.to_image()
            best_t = t
        if t > target_sec + 0.18:
            break
    container.close()
    if best is None:
        raise RuntimeError(f"Could not decode {path} near {target_sec}s")
    best = apply_rotation(best, rot, force_portrait=force_portrait)
    return best, best_t


def make_coordinate_grid(img, step: int = 50):
    from PIL import Image, ImageDraw

    g = img.copy().convert("RGBA")
    overlay = Image.new("RGBA", g.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    font = find_font(16, bold=True)
    W, H = g.size
    major_step = step * 2
    for x in range(0, W, step):
        major = (x % major_step == 0)
        col = (0, 255, 255, 145) if major else (0, 255, 255, 65)
        d.line([(x, 0), (x, H)], fill=col, width=2 if major else 1)
        if major and x > 0:
            d.rectangle([x - 20, 2, x + 22, 22], fill=(0, 0, 0, 175))
            d.text((x - 16, 3), str(x), fill=(255, 255, 0, 255), font=font)
            d.rectangle([x - 20, H - 24, x + 22, H - 4], fill=(0, 0, 0, 175))
            d.text((x - 16, H - 23), str(x), fill=(255, 255, 0, 255), font=font)
    for y in range(0, H, step):
        major = (y % major_step == 0)
        col = (255, 255, 0, 145) if major else (255, 255, 0, 65)
        d.line([(0, y), (W, y)], fill=col, width=2 if major else 1)
        if major and y > 0:
            d.rectangle([2, y - 10, 44, y + 10], fill=(0, 0, 0, 175))
            d.text((5, y - 9), str(y), fill=(0, 255, 255, 255), font=font)
            d.rectangle([W - 46, y - 10, W - 4, y + 10], fill=(0, 0, 0, 175))
            d.text((W - 43, y - 9), str(y), fill=(0, 255, 255, 255), font=font)
    return Image.alpha_composite(g, overlay).convert("RGB")


def cmd_grid(args):
    from PIL import Image

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = []
    for item in args.times.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            name, sec_s = item.split("=", 1)
            specs.append((name.strip(), float(sec_s.strip())))
        else:
            sec = float(item)
            specs.append((f"frame_{sec:.2f}s".replace(".", "_"), sec))

    results = []
    for name, sec in specs:
        im, actual_t = grab_frame_pyav(args.input, sec, force_portrait=args.force_portrait)
        box = parse_crop(args.crop, im.width, im.height)
        cropped = im.crop(box)
        out_w = args.out_width
        out_h = int(round(out_w * cropped.height / cropped.width))
        resized = cropped.resize((out_w, out_h), Image.Resampling.LANCZOS)
        clean_path = out_dir / f"{name}.png"
        grid_path = out_dir / f"{name}_grid.png"
        resized.save(clean_path)
        make_coordinate_grid(resized, step=args.step).save(grid_path)
        results.append({
            "name": name,
            "requested_sec": sec,
            "actual_sec": round(actual_t, 3),
            "size": [out_w, out_h],
            "clean_png": str(clean_path),
            "grid_png": str(grid_path),
        })
    print(json.dumps(results, ensure_ascii=False, indent=2))


def cmd_sheet(args):
    import av
    from PIL import Image, ImageDraw

    cols, rows = [int(x) for x in args.tile.lower().split("x")]
    max_cells = cols * rows
    if args.fps:
        times = [args.start + i / args.fps for i in range(max_cells) if (i / args.fps) <= args.duration + 1e-6]
    else:
        step = args.duration / max(1, max_cells - 1)
        times = [args.start + i * step for i in range(max_cells)]
    times = times[:max_cells]

    container = av.open(args.input)
    stream = container.streams.video[0]
    rot = get_rotation(args.input)
    tb = float(stream.time_base)
    try:
        container.seek(int(max(0.0, args.start - 1.5) / tb), stream=stream)
    except Exception:
        pass

    sampled = []
    next_i = 0
    for frame in container.decode(video=0):
        if next_i >= len(times):
            break
        t = float(frame.pts * stream.time_base) if frame.pts is not None else 0.0
        if t + 0.02 >= times[next_i]:
            im = apply_rotation(frame.to_image(), rot, force_portrait=args.force_portrait)
            sampled.append((t, im))
            next_i += 1
        if t > args.start + args.duration + 0.5:
            break
    container.close()

    if not sampled:
        raise RuntimeError("No frames extracted for contact sheet")

    box = parse_crop(args.crop, sampled[0][1].width, sampled[0][1].height)
    cw_raw = box[2] - box[0]
    ch_raw = box[3] - box[1]
    cell_w = args.cell
    cell_h = int(round(cell_w * ch_raw / cw_raw))

    actual_rows = math.ceil(len(sampled) / cols)
    sheet = Image.new("RGB", (cols * cell_w, actual_rows * cell_h), (12, 18, 32))
    font = find_font(22, bold=True)
    for idx, (t, im) in enumerate(sampled):
        tile = im.crop(box).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(tile)
        ts = f"{t:05.2f}s"
        tw = int(d.textlength(ts, font=font))
        d.rectangle([8, 8, 8 + tw + 14, 38], fill=(0, 0, 0))
        d.text((15, 10), ts, fill=(255, 230, 60), font=font)
        r, c = divmod(idx, cols)
        sheet.paste(tile, (c * cell_w, r * cell_h))

    out_abs = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_abs) or ".", exist_ok=True)
    sheet.save(out_abs, quality=90)
    print(json.dumps({
        "output": out_abs,
        "frames": len(sampled),
        "grid": f"{cols}x{actual_rows}",
        "size": [sheet.width, sheet.height],
    }, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description="Video preparation & keyframe extraction for fitness pose analysis")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Inspect video resolution, rotation, FPS, and size")
    p_probe.add_argument("input", help="Input video path")
    p_probe.set_defaults(func=cmd_probe)

    p_tr = sub.add_parser("transcode", help="Downscale 4K/large video to 720p H.264 (<100 MB)")
    p_tr.add_argument("input", help="Input video path")
    p_tr.add_argument("output", help="Output MP4 path")
    p_tr.add_argument("--width", type=int, default=720, help="Target width in px (default: 720)")
    p_tr.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    p_tr.add_argument("--crf", type=int, default=25, help="H.264 CRF quality (default: 25)")
    p_tr.add_argument("--preset", default="veryfast", help="x264 preset (default: veryfast)")
    p_tr.add_argument("--start", type=float, default=None, help="Optional trim start (sec)")
    p_tr.add_argument("--end", type=float, default=None, help="Optional trim end (sec)")
    p_tr.add_argument("--no-audio", action="store_true", help="Drop audio stream")
    p_tr.add_argument("--force-wsl", action="store_true", help="Force WSL ffmpeg on Windows")
    p_tr.set_defaults(func=cmd_transcode)

    p_grid = sub.add_parser("grid", help="Extract cropped PNG keyframes + 50px coordinate grids")
    p_grid.add_argument("input", help="Input video path")
    p_grid.add_argument("out_dir", help="Output directory for PNGs")
    p_grid.add_argument("--times", required=True, help="Comma-separated name=sec pairs, e.g. setup=12.6,bottom=22.1")
    p_grid.add_argument("--crop", default=None, help="Crop box x0,y0,x1,y1 (0..1 normalized or pixels)")
    p_grid.add_argument("--out-width", type=int, default=900, help="Output width per PNG (default: 900)")
    p_grid.add_argument("--step", type=int, default=50, help="Grid line spacing in px (default: 50)")
    p_grid.add_argument("--force-portrait", action="store_true", help="Rotate landscape frame 90deg CW if metadata missing")
    p_grid.set_defaults(func=cmd_grid)

    p_sheet = sub.add_parser("sheet", help="Extract cropped sub-second contact sheet with timestamps")
    p_sheet.add_argument("input", help="Input video path")
    p_sheet.add_argument("output", help="Output JPG path")
    p_sheet.add_argument("--start", type=float, required=True, help="Start time (sec)")
    p_sheet.add_argument("--duration", type=float, required=True, help="Window duration (sec)")
    p_sheet.add_argument("--fps", type=float, default=None, help="Sample rate (defaults to evenly fill tile)")
    p_sheet.add_argument("--crop", default=None, help="Crop box x0,y0,x1,y1 (0..1 normalized or pixels)")
    p_sheet.add_argument("--tile", default="4x3", help="Columns x Rows, e.g. 4x3")
    p_sheet.add_argument("--cell", type=int, default=450, help="Width per tile cell in px (default: 450)")
    p_sheet.add_argument("--force-portrait", action="store_true", help="Rotate landscape frame 90deg CW if metadata missing")
    p_sheet.set_defaults(func=cmd_sheet)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
