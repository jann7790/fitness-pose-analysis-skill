---
name: fitness-pose-analysis
description: >-
  Analyze gym and fitness exercise videos (deadlift, RDL, squat, push-up, or
  general side-view lifts) using local/remote RTMPose Halpe-26 human pose
  estimation, dynamic inverse-kinematics (IK) ideal target skeleton overlays,
  high-resolution keyframe spine-curvature comparison posters, bar-path
  telemetry, and actionable coaching reports. Use when the user asks to analyze
  lifting form, track bar path or joint angles, annotate actual vs ideal pose
  on workout videos/frames, or run human pose estimation on exercise footage.
---

# Fitness Pose Estimation & Exercise Form Analysis

End-to-end biomechanical form analysis workflow combining multimodal visual inspection, **RTMPose-m Halpe-26 (`rtmlib` `BodyWithFeet`)** 30 fps tracking with true-proportion inverse-kinematics (IK) target overlays, and high-resolution keyframe spinal-curvature comparison posters.

## Analysis Modes (Choose by User Request)

| Mode | When to Use | Pipeline |
| :--- | :--- | :--- |
| **1. Fast Form Check** | User just shares a workout video and asks for form feedback | `video_prep.py transcode` (if >95 MB) -> multimodal `read_file` -> optional `video_prep.py sheet` for key reps -> structured coaching report |
| **2. Keyframe Spine & Ideal Pose Poster** | User asks for key-pose skeleton markup, ideal posture comparison, or spinal rounding check (setup/bottom/lockout) | `video_prep.py grid` -> read `*_grid.png` to pinpoint anatomical joints (including thoracic/lumbar curvature) -> `render_keyframe_poster.py` -> inspect poster |
| **3. Full-Video 30 fps Pose & IK Overlay** | User asks for frame-by-frame pose estimation video, bar path tracking, rep counting, and live HUD metrics | `video_prep.py transcode` -> `run_pose_analysis.py` (local or SSH host) -> inspect 4-panel preview strip -> deliver MP4 + JSON telemetry + coaching report |

> **Why combine Mode 2 and Mode 3?** Standard 2D pose models (including Halpe-26 and COCO-17) draw `hip -> neck (C7)` as a straight line and **cannot measure lumbar/thoracic rounding**. Use Mode 3 for full-set quantitative telemetry, bar path, rep counting, and dynamic IK video; use Mode 2 whenever rounded-back posture or precise spinal curvature needs visual illustration.

---

## Step-by-Step Workflow

### Step 1: Probe & Prepare Video (`scripts/video_prep.py`)

Phone 4K videos frequently exceed the 100 MB multimodal `read_file` limit and carry portrait rotation metadata (`rotate=90`). Always probe first:

```bash
python scripts/video_prep.py probe "<video_path>"
```

`rotation_deg` is the clockwise turn needed to show the video upright; `display_width`/`display_height`, `sheet`, and `grid` already apply it. If frames still come out sideways, pass `--force-portrait`.

- If size > **95 MB** (or before uploading to a remote GPU host), transcode to 720p H.264 (typically shrinks 350 MB -> 8-12 MB and bakes in portrait rotation; auto-falls back to `wsl ffmpeg` on Windows):

```bash
python scripts/video_prep.py transcode "<video_path>" "<work_dir>/video_720p.mp4" --width 720 --fps 30 --crf 25
```

- Read `<work_dir>/video_720p.mp4` with `read_file` to identify:
  1. Exercise type & variant (`conventional`, `rdl`, `squat`, `pushup`, `general`)
  2. Active lifting time window (`--start`, `--end` in seconds)
  3. Camera angle (pure 90 deg side view vs rear-quarter oblique) & background gym-goers (for `--roi`)
  4. Equipment context (shoes, crash pads / blocks, plate diameter)
- Optional high-res sub-second contact sheet for close visual inspection of specific reps:

```bash
python scripts/video_prep.py sheet "<video_path>" "<work_dir>/rep1_sheet.jpg" --start 11.4 --duration 4.8 --fps 2.5 --crop 0.19,0.32,0.94,0.74 --tile 4x3
```

---

### Step 2A: Full-Video 30 fps RTMPose Halpe-26 Tracking (`scripts/run_pose_analysis.py`)

Why **RTMPose-m Halpe-26 (`BodyWithFeet`)**: unlike COCO-17, Halpe-26 natively predicts **NECK (C7)**, **PELVIS**, **HEEL**, and **TOE**, enabling accurate midfoot plumb lines (`0.5 * (heel_x + toe_x)`), cervical hyperextension angles, and strong resistance against black bumper-plate occlusion.

1. Check execution environment:
   - **Local**: Requires `rtmlib`, `opencv-python-headless`, `onnxruntime`, `scipy`, `pillow`, `numpy`, and `ffmpeg` (see [requirements.txt](./requirements.txt)). Using a dedicated venv such as `~/.venv-pose` avoids polluting base Python.
   - **Remote SSH host** (optional GPU/CPU offload): follow [references/remote-ssh-workflow.md](./references/remote-ssh-workflow.md).
2. Run frame-by-frame analysis (use `--roi` to crop around the lifter — this cuts CPU inference time ~3x and eliminates background gym-goers):

```bash
python scripts/run_pose_analysis.py \
  --input "<work_dir>/video_720p.mp4" \
  --output "<out_dir>/pose_analysis.mp4" \
  --mode conventional \
  --start 7.5 --end 46.0 \
  --roi 0.23,0.16,0.86,0.72 \
  --side auto \
  --title "硬舉逐幀骨架分析（傳統硬舉目標對照）"
```

Supported `--mode` values:
- `conventional` (alias `deadlift`): Conventional deadlift dynamic IK overlay (shins vertical above knee then angling to kiss bar, torso >= 30 deg, neutral neck, midfoot plumb line, bar path trail & horizontal drift in cm).
- `rdl`: Romanian deadlift IK overlay (near-vertical shins ~4.5 deg, hip hinge dominant, torso >= 22 deg, neutral neck, midfoot plumb line).
- `squat`: Side-view squat IK overlay (shin-torso parallelism, hip-below-knee parallel depth check, knee flexion, midfoot bar path).
- `pushup`: Side-view push-up alignment overlay (ankle-hip-shoulder straight-line sag/pike check, elbow flexion depth, neutral neck).
- `general`: Universal Halpe-26 tracker with smoothed skeleton, midfoot plumb line, wrist/hip trails, live joint angles, and JSON telemetry.

**Camera view (`--view auto|side|oblique`)**: `auto` compares how far the left and right leg joints sit apart on screen (> 0.15 shin lengths = oblique). When oblique, the bar/midfoot offset shows as `不判定`, no offset warnings are raised, squat depth is not marked as passed, and the JSON has `camera_view: "oblique"` with the raw offsets moved under `raw_2d_unreliable`. **Never coach bar path or balance from those raw values.** Use `--view side` only if the detection is clearly wrong.

**Keypoint cache**: Inference saves `<output_stem>_kpts.npz`. Re-running with different `--mode`, `--title`, or visual tweaks reloads cached keypoints in ~2s and re-renders in ~20s (pass `--force-infer` to re-run inference).

---

### Step 2B: High-Res Keyframe Spine-Curvature Poster (`scripts/render_keyframe_poster.py`)

Use when exact lumbar/thoracic rounding or 4-phase side-by-side comparison (e.g., Setup / Bottom / Lockout) is requested:

1. Extract cropped keyframes + 50 px coordinate grids:

```bash
python scripts/video_prep.py grid "<video_path>" "<work_dir>/frames" \
  --times setup=12.6,bottom=22.1,lockout=23.35 \
  --crop 0.14,0.18,0.92,0.68 --out-width 900 --step 50
```

2. Open every `*_grid.png` with `read_file` to verify the exact inflection timestamp (re-extract if head is clipped or frame is before/after true bottom) and read pixel coordinates for `heel`, `ankle`, `toe`, `knee`, `hip`, `lumbar`, `thoracic`, `c7`, `ear`, `shoulder`, `elbow`, `wrist`.
3. Generate a JSON template and fill in the measured coordinates + actual segment lengths (`L_torso`, `L_neck`, `sh_back`, `sh_chest`):

```bash
python scripts/render_keyframe_poster.py --init-example "<work_dir>/pose_spec.json"
python scripts/render_keyframe_poster.py --spec "<work_dir>/pose_spec.json"
```

---

### Step 3: Mandatory Visual QA & Validation

**Never deliver images or videos without inspecting them first:**

1. Call `read_file` on `<output_stem>_preview.jpg` (the 4-panel horizontal strip from `run_pose_analysis.py`) and/or the rendered `summary_2x2.png` poster.
2. Verify all 5 QA checks:
   - **Subject lock**: Red skeleton tracks the actual lifter across all 4 panels (not a background person).
   - **Facing & side alignment**: Near-side joints and green IK skeleton face the same direction as the lifter.
   - **Zero tofu (`□`) glyphs**: All Traditional Chinese HUD text, pill badges, and degree symbols render crisply (never use unsupported Unicode emoji symbols like `⚠` or `✓` in PIL with `msjh.ttc`).
   - **No overlaps**: Top HUD cards, legend pills, callout boxes, and footer bars do not clip the lifter's head or cover key joints.
   - **Sanity-check telemetry** (`*_stats.json`): Confirm `reps_detected` matches visual count and angles are physically reasonable.
3. If a visual tweak is needed on a full video, edit parameters and re-run `run_pose_analysis.py` using the cached `*_kpts.npz` (skips inference).

---

### Step 4: Coaching Report & Honest Caveats

Read [references/biomechanics-rubrics.md](./references/biomechanics-rubrics.md) for exercise-specific standards and coaching cues, then structure the report as:

1. **What they did well** (preserve good mechanics first).
2. **Prioritized corrections** (safety-critical spinal/bracing issues first -> alignment/efficiency -> footwear/equipment).
3. **Concrete gym cues & 5-second drills** (e.g., lat-engagement "armpit squeeze" feel for deadlift bar path).
4. **Quantitative telemetry summary table** + embedded preview images + clickable file links to outputs.
5. **Camera-angle honesty**: Always state 2D projection caveats (e.g., an oblique, floor-level view can fake a bar-to-midfoot offset of 5-15 cm and shift torso angle by 10+ deg, so check `camera_view` in the JSON first; single-camera 2D pose cannot measure bilateral valgus/asymmetry).
