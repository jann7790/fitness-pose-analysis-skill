# Local, WSL & Remote SSH Execution Guide

Practical runbook for running `video_prep.py` and `run_pose_analysis.py` smoothly on local Windows/macOS/Linux, Windows + WSL, or a remote SSH GPU/CPU host.

---

## 1. Environment Options

### Option A: Local Dedicated Pose Venv (Recommended — Zero Network Latency)
Create an isolated virtual environment (Python 3.9–3.13) so pose dependencies never pollute your base Python:

```bash
# Linux / macOS
python3 -m venv ~/.venv-pose
~/.venv-pose/bin/pip install -r requirements.txt

# Windows PowerShell
python -m venv "$env:USERPROFILE\.venv-pose"
& "$env:USERPROFILE\.venv-pose\Scripts\pip.exe" install -r requirements.txt
```

- **GPU acceleration (optional)**: Install `onnxruntime-gpu` instead of `onnxruntime` if CUDA / cuDNN is configured, then pass `--device cuda`. Even on CPU (`--device cpu`), ROI-cropped 720p inference with `--det-freq 15` runs ~1,200 frames in ~55–70 seconds.
- **H.264 re-encoding on Windows**: Both `video_prep.py` and `run_pose_analysis.py` automatically fall back to `wsl ffmpeg` if native `ffmpeg` is not on Windows `PATH`.

### Option B: Remote SSH Host (Optional GPU/CPU Offload)
If analyzing many videos or running on a lightweight laptop, set up the same isolated venv on a remote SSH host (e.g., `<user>@<gpu-host>` with working folder `~/pose_work` or `C:\Users\<user>\pose_work`).

---

## 2. Critical Windows OpenSSH Rules (Avoid Quoting Bugs!)

When `ssh <user>@<windows-host> ...` connects to a **Windows** OpenSSH host (`cmd.exe` default shell):
1. **NEVER pass complex inline `python -c "..."` strings over SSH** — Windows OpenSSH strips inner quotes and breaks Python syntax (`SyntaxError: invalid syntax`).
2. **NEVER pass unescaped PowerShell pipes (`|`) or bash redirects (`2>/dev/null`, `|| true`)** directly to Windows `cmd.exe`.
3. **ALWAYS use one of these two reliable patterns**:
   - **Pattern 1 (Best for production scripts)**: `scp` the `.py` script and 720p video to the remote folder, then run with clean arguments:
     ```powershell
     scp -o BatchMode=yes scripts/run_pose_analysis.py "<work_dir>/video_720p.mp4" <user>@<host>:C:/Users/<user>/pose_work/
     ssh -o BatchMode=yes <user>@<host> C:\Users\<user>\pose_work\venv\Scripts\python.exe C:\Users\<user>\pose_work\run_pose_analysis.py --input C:\Users\<user>\pose_work\video_720p.mp4 --output C:\Users\<user>\pose_work\pose_out.mp4 --mode conventional --start 7.5 --end 46.0 --roi 0.23,0.16,0.86,0.72
     scp -o BatchMode=yes <user>@<host>:C:/Users/<user>/pose_work/pose_out.mp4 <user>@<host>:C:/Users/<user>/pose_work/pose_out_preview.jpg <user>@<host>:C:/Users/<user>/pose_work/pose_out_stats.json "<out_dir>/"
     ```
   - **Pattern 2 (Best for quick remote diagnostics)**: Write a tiny local `probe.py` and pipe via stdin:
     ```powershell
     Get-Content probe.py | ssh -o BatchMode=yes <user>@<host> C:\Users\<user>\pose_work\venv\Scripts\python.exe -
     ```

---

## 3. Performance & Timeout Tips

- **Always transcode 4K -> 720p before uploading or tracking**: Drops file size from ~350 MB to ~7–10 MB and keeps RTMPose memory & CPU fast.
- **Always pass `--roi`, `--x-range`, and `--start`/`--end`**: Tightly cropping around the lifter with `--det-freq 15` (and internal `tracking=False`) drops inference time by ~3x and eliminates false subject switches to background gym-goers.
- **Run sequentially on first execution**: First run downloads ~140 MB of ONNX checkpoints (`yolox_m_8xb8-300e_humanart` and `rtmpose-m_simcc-body7_pt-body7-halpe26`) into `~/.cache/rtmlib/hub/checkpoints/`. Avoid launching parallel jobs before the cache is populated.
- **Leverage `.npz` keypoint caching**: Once `<output_stem>_kpts.npz` exists next to the output video, re-rendering with a different `--mode`, `--title`, or visual tweaks skips inference and completes in ~20–45 seconds.
