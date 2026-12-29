# Fitness Pose Analysis Skill

An AI coding-agent skill (`SKILL.md` + executable Python pipeline) for coach-grade gym and resistance-training video analysis using **RTMPose-m Halpe-26 (`rtmlib` `BodyWithFeet`)**, dynamic **Inverse Kinematics (IK)** ideal target skeleton overlays, and high-resolution **keyframe spinal-curvature comparison posters**.

## Features

- **4K Phone Video Preparation (`scripts/video_prep.py`)**:
  - Probes resolution, FPS, rotation metadata, and file size.
  - Transcodes >100 MB 4K phone videos to 720p H.264 (~8–10 MB, baking in portrait rotation, with automatic `wsl ffmpeg` fallback on Windows).
  - Extracts cropped sub-second contact sheets with crisp timestamps and 50 px coordinate-grid keyframes (`*_grid.png`).
- **Full-Video 30 fps Pose Tracking + Dynamic IK Overlay (`scripts/run_pose_analysis.py`)**:
  - Uses **RTMPose-m Halpe-26 (`BodyWithFeet`)** — natively predicts **C7/Neck**, **Pelvis**, **Heel**, and **Toe** for midfoot plumb lines and cervical hyperextension measurement.
  - Automatic camera-side & facing-direction detection (`left` / `right`, `+1` / `-1`).
  - Oblique-camera detection (`--view auto|side|oblique`): stops judging bar/midfoot offset when the angle would fake it.
  - ROI cropping + foreground ankle/height subject locking to ignore background gym-goers.
  - Straight-arm bumper-plate wrist occlusion guard + contralateral wrist fallback + Savitzky-Golay smoothing.
  - True-proportion rigid-body **IK target skeleton** scaled to the lifter's measured limb segment lengths (`conventional`/`deadlift`, `rdl`, `squat`, `pushup`, `general`).
  - Keypoint `.npz` caching (~20–45s re-render without re-running inference), zero-tofu CJK HUD, H.264 output with original trimmed audio, 4-panel QA preview strip, and JSON telemetry.
- **High-Res Keyframe Spine-Curvature Poster (`scripts/render_keyframe_poster.py`)**:
  - Complements 2D pose models (which only connect `hip -> neck` as a straight line) with Catmull-Rom curved spines (`hip -> lumbar -> thoracic -> c7`), green dashed ideal overlays, yellow correction arrows, callout badges, and 2×2 posters.
- **Evidence-Based Rubrics & Honest 2D Caveats (`references/biomechanics-rubrics.md`)**:
  - Structured coaching standards for Conventional Deadlift, RDL, Squat, and Push-Up plus explicit single-camera 2D perspective distortion disclosures.

---

## Install

### Via `skills` CLI (Claude Code, Codex, Antigravity, Cursor, etc.)

```bash
npx skills add jann7790/fitness-pose-analysis-skill
```

### Manual Clone & Link

```bash
git clone https://github.com/jann7790/fitness-pose-analysis-skill.git ~/.agents/skills/fitness-pose-analysis

# Link to the agent harnesses you use (Linux / macOS):
ln -s ~/.agents/skills/fitness-pose-analysis ~/.claude/skills/fitness-pose-analysis
ln -s ~/.agents/skills/fitness-pose-analysis ~/.codex/skills/fitness-pose-analysis
ln -s ~/.agents/skills/fitness-pose-analysis ~/.gemini/config/skills/fitness-pose-analysis
```

On Windows PowerShell (no admin privileges needed using directory junctions):

```powershell
git clone https://github.com/jann7790/fitness-pose-analysis-skill.git "$env:USERPROFILE\.agents\skills\fitness-pose-analysis"
cmd /c mklink /J "$env:USERPROFILE\.claude\skills\fitness-pose-analysis" "$env:USERPROFILE\.agents\skills\fitness-pose-analysis"
cmd /c mklink /J "$env:USERPROFILE\.codex\skills\fitness-pose-analysis" "$env:USERPROFILE\.agents\skills\fitness-pose-analysis"
cmd /c mklink /J "$env:USERPROFILE\.gemini\config\skills\fitness-pose-analysis" "$env:USERPROFILE\.agents\skills\fitness-pose-analysis"
```

### Python Environment Setup

```bash
python -m venv ~/.venv-pose
~/.venv-pose/bin/pip install -r ~/.agents/skills/fitness-pose-analysis/requirements.txt
```

`ffmpeg` on `PATH` (or in WSL on Windows) is recommended for 4K→720p transcoding and H.264 audio re-muxing.

---

## Quick CLI Examples

```bash
# 1. Probe & transcode a large 4K phone video
python scripts/video_prep.py probe workout.mp4
python scripts/video_prep.py transcode workout.mp4 work/workout_720p.mp4 --width 720 --fps 30

# 2. Run 30 fps RTMPose Halpe-26 + dynamic IK overlay
~/.venv-pose/bin/python scripts/run_pose_analysis.py \
  --input work/workout_720p.mp4 \
  --output work/pose_rdl.mp4 \
  --mode rdl \
  --start 8.0 --end 50.0 \
  --roi 0.20,0.20,0.75,0.70 \
  --side auto

# 3. Extract coordinate-grid keyframes & render a spine-curvature comparison poster
python scripts/video_prep.py grid work/workout_720p.mp4 work/frames --times setup=12.6,bottom=22.1,lockout=23.35
python scripts/render_keyframe_poster.py --init-example work/pose_spec.json
python scripts/render_keyframe_poster.py --spec work/pose_spec.json
```

---

## Repository Layout

```text
fitness-pose-analysis-skill/
├── README.md
├── SKILL.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── video_prep.py
│   ├── run_pose_analysis.py
│   └── render_keyframe_poster.py
└── references/
    ├── biomechanics-rubrics.md
    └── remote-ssh-workflow.md
```
