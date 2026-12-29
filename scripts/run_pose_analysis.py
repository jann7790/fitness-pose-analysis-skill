#!/usr/bin/env python3
"""
Full-video 30 fps RTMPose-m Halpe-26 (rtmlib BodyWithFeet) fitness pose analyzer.
Features:
- ROI-cropped tracking + background gym-goer filtering
- Contralateral wrist fallback for bumper-plate occlusion + Savitzky-Golay smoothing
- Automatic facing-direction & camera-side detection (left-facing or right-facing)
- True-proportion Inverse Kinematics (IK) ideal target skeleton overlay (conventional, rdl, squat, pushup, general)
- Keypoint .npz caching for fast ~20s re-rendering without repeating inference
- Zero-tofu CJK HUD + H.264 re-encoding (preserving audio) + 4-panel QA preview strip + JSON telemetry
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import find_peaks, savgol_filter

# Halpe-26 keypoint indices
NOSE = 0
L_EAR, R_EAR = 3, 4
L_SH, R_SH = 5, 6
L_ELB, R_ELB = 7, 8
L_WRI, R_WRI = 9, 10
L_HIP, R_HIP = 11, 12
L_KNE, R_KNE = 13, 14
L_ANK, R_ANK = 15, 16
HEAD, NECK, PELVIS = 17, 18, 19
L_TOE, R_TOE = 20, 21
L_HEEL, R_HEEL = 24, 25

DEFAULT_TITLES = {
    "conventional": "硬舉逐幀骨架分析（傳統硬舉目標對照）",
    "rdl": "硬舉逐幀骨架分析（羅馬尼亞硬舉 RDL 對照）",
    "squat": "深蹲逐幀骨架分析（側面力學目標對照）",
    "pushup": "伏地挺身逐幀骨架分析（身體直線與深度檢核）",
    "general": "健身動作逐幀骨架追蹤與關節角度分析",
}


def load_font(size: int, bold: bool = True):
    candidates = (
        [
            r"C:\Windows\Fonts\msjhbd.ttc",
            r"C:\Windows\Fonts\msyhbd.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\msjh.ttc",
            r"C:\Windows\Fonts\msyh.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def parse_roi(roi_str: str | None, W: int, H: int) -> tuple[int, int, int, int]:
    if not roi_str:
        return (0, 0, W, H)
    vals = [float(x.strip()) for x in roi_str.split(",")]
    if len(vals) != 4:
        raise ValueError("--roi must be x0,y0,x1,y1 (normalized 0..1 or pixels)")
    if all(0.0 <= v <= 1.0 for v in vals):
        x0, y0, x1, y1 = int(round(vals[0] * W)), int(round(vals[1] * H)), int(round(vals[2] * W)), int(round(vals[3] * H))
    else:
        x0, y0, x1, y1 = [int(round(v)) for v in vals]
    return (max(0, min(W - 1, x0)), max(0, min(H - 1, y0)), max(1, min(W, x1)), max(1, min(H, y1)))


def select_lifter(kpts, scores, prev_state, W: int, H: int, x_min_frac: float, x_max_frac: float):
    """Pick the primary foreground lifter and ignore smaller/walking background gym-goers."""
    if kpts is None or len(kpts) == 0:
        return None, None, prev_state
    best_i = None
    best_cost = 1e18
    best_state = None
    for i in range(len(kpts)):
        kp = kpts[i]
        sc = scores[i]
        key_idx = [R_SH, L_SH, R_HIP, L_HIP, R_KNE, L_KNE, R_ANK, L_ANK]
        valid = sc[key_idx] > 0.25
        if valid.sum() < 4:
            continue
        ys = kp[key_idx][valid, 1]
        xs = kp[key_idx][valid, 0]
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        h_span = float(np.max(ys) - np.min(ys))
        if cx < x_min_frac * W or cx > x_max_frac * W:
            continue
        # Estimate foot anchor (ankle median)
        ank_pts = [kp[idx] for idx in (R_ANK, L_ANK) if sc[idx] > 0.25]
        ank = tuple(np.mean(ank_pts, axis=0)) if ank_pts else (cx, float(np.max(ys)))

        if prev_state is not None:
            prev_c, prev_ank, prev_h = prev_state
            d_c = math.hypot(cx - prev_c[0], cy - prev_c[1])
            d_ank = math.hypot(ank[0] - prev_ank[0], ank[1] - prev_ank[1])
            # Reject background walkers far from planted feet or much smaller than foreground lifter
            if d_c > max(150.0, 0.22 * W) or d_ank > max(120.0, 0.18 * W):
                continue
            if prev_h > 80.0 and h_span < prev_h * 0.52:
                continue
            cost = d_c + 1.4 * d_ank + 0.35 * max(0.0, prev_h - h_span)
        else:
            cost = abs(cx - 0.50 * W) - 1.8 * h_span
        if cost < best_cost:
            best_cost = cost
            best_i = i
            new_h = h_span if prev_state is None else (0.9 * prev_state[2] + 0.1 * h_span)
            best_state = ((cx, cy), ank, new_h)
    if best_i is None:
        return None, None, prev_state
    return kpts[best_i].copy(), scores[best_i].copy(), best_state


def smooth_series(arr: np.ndarray, conf: np.ndarray, min_conf: float = 0.28, win: int = 9, poly: int = 2) -> np.ndarray:
    """Interpolate low-confidence gaps then apply Savitzky-Golay smoothing."""
    N = len(arr)
    out = arr.copy().astype(float)
    good = (conf >= min_conf) & np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1]) & ((arr[:, 0] > 0) | (arr[:, 1] > 0))
    if good.sum() < 5:
        good = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1]) & (arr[:, 0] > 0)
    if good.sum() < 5:
        return out
    idx = np.arange(N)
    for c in range(2):
        out[:, c] = np.interp(idx, idx[good], arr[good, c])
    w = min(win, N if N % 2 == 1 else N - 1)
    if w >= poly + 2:
        out[:, 0] = savgol_filter(out[:, 0], w, poly)
        out[:, 1] = savgol_filter(out[:, 1], w, poly)
    return out


def angle_deg_facing(p1, p2, facing: int = 1) -> float:
    """Angle of vector p1->p2 above horizontal along facing direction (+1 right, -1 left)."""
    dx = facing * (p2[0] - p1[0])
    dy = -(p2[1] - p1[1])
    return math.degrees(math.atan2(dy, dx))


def interior_angle(a, b, c) -> float:
    """Interior angle at vertex b between rays b->a and b->c, in [0, 180]."""
    v1 = np.array([a[0] - b[0], a[1] - b[1]], dtype=float)
    v2 = np.array([c[0] - b[0], c[1] - b[1]], dtype=float)
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_v = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_v))


def circle_intersect_upper(c1, r1: float, c2, r2: float):
    """Return the higher (smaller y) intersection of two circles, or None."""
    dx = c2[0] - c1[0]
    dy = c2[1] - c1[1]
    d = math.hypot(dx, dy)
    if d < 1e-6 or d > r1 + r2 or d < abs(r1 - r2):
        return None
    a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    h = math.sqrt(max(0.0, r1 * r1 - a * a))
    xm = c1[0] + a * dx / d
    ym = c1[1] + a * dy / d
    rx = -dy * (h / d)
    ry = dx * (h / d)
    pA = (xm + rx, ym + ry)
    pB = (xm - rx, ym - ry)
    return pA if pA[1] < pB[1] else pB


def detect_side_and_facing(all_kpts: np.ndarray, all_scores: np.ndarray, side_arg: str, facing_arg: int | None):
    """Detect camera-facing side ('right'/'left') and facing direction (+1 right, -1 left)."""
    r_idx = [R_SH, R_HIP, R_KNE, R_ANK]
    l_idx = [L_SH, L_HIP, L_KNE, L_ANK]
    if side_arg in ("right", "left"):
        side = side_arg
    else:
        r_conf = float(np.mean(all_scores[:, r_idx]))
        l_conf = float(np.mean(all_scores[:, l_idx]))
        side = "right" if r_conf >= l_conf else "left"

    if facing_arg in (1, -1):
        facing = facing_arg
    else:
        toe_i, heel_i = (R_TOE, R_HEEL) if side == "right" else (L_TOE, L_HEEL)
        valid = (all_scores[:, toe_i] > 0.25) & (all_scores[:, heel_i] > 0.25)
        if valid.sum() >= 10:
            dx_foot = float(np.median(all_kpts[valid, toe_i, 0] - all_kpts[valid, heel_i, 0]))
            facing = 1 if dx_foot >= 0 else -1
        else:
            # Fallback to nose relative to neck
            valid_h = (all_scores[:, NOSE] > 0.25) & (all_scores[:, NECK] > 0.25)
            if valid_h.sum() >= 10:
                dx_head = float(np.median(all_kpts[valid_h, NOSE, 0] - all_kpts[valid_h, NECK, 0]))
                facing = 1 if dx_head >= 0 else -1
            else:
                facing = 1 if side == "right" else -1
    return side, facing


OBLIQUE_SEP_RATIO = 0.15


def lateral_separation_ratio(all_kpts: np.ndarray, all_scores: np.ndarray, idx: np.ndarray, L_shin: float) -> float | None:
    """How far left/right leg joints sit apart horizontally, in shin lengths (~0 in a true side view).

    Off-axis cameras pull joints at different distances from the lens apart, which fakes a
    bar-to-midfoot offset of 5-15 cm. Returns None when the far leg is never visible.
    """
    ratios = []
    for r, l in ((R_ANK, L_ANK), (R_KNE, L_KNE), (R_HIP, L_HIP)):
        ok = idx[(all_scores[idx, r] > 0.4) & (all_scores[idx, l] > 0.4)]
        if len(ok) >= 10:
            ratios.append(abs(float(np.median(all_kpts[ok, r, 0] - all_kpts[ok, l, 0]))) / max(1.0, L_shin))
    return max(ratios) if ratios else None


def solve_ideal_deadlift(
    mode: str, p: float, facing: int, ankle, midfoot_x: float, y_bar: float,
    L_shin: float, L_thigh: float, L_torso: float, L_neck: float, L_arm: float,
    sh_back: float, sh_chest: float
):
    """Exact rigid-body Target Ideal Skeleton for Conventional Deadlift or RDL at progress p in [0, 1]."""
    p = float(np.clip(p, 0.0, 1.0))
    if mode == "conventional":
        shin_p = max(0.0, (p - 0.40) / 0.60)
        shin_deg = 11.0 * (shin_p ** 1.1)
        thigh_deg = 2.0 + 48.0 * (p ** 1.05)
        min_torso_deg = 30.0
    else:  # rdl
        shin_deg = 4.5 * p
        thigh_deg = 2.0 + 36.0 * (p ** 0.95)
        min_torso_deg = 22.0

    sr = math.radians(shin_deg)
    tr = math.radians(thigh_deg)
    knee = (ankle[0] + facing * L_shin * math.sin(sr), ankle[1] - L_shin * math.cos(sr))
    hip = (knee[0] - facing * L_thigh * math.sin(tr), knee[1] - L_thigh * math.cos(tr))
    wrist = (midfoot_x, y_bar)

    L_hip_sh = math.hypot(L_torso - sh_back, sh_chest)
    sh_sol = circle_intersect_upper(hip, L_hip_sh, wrist, L_arm)

    if sh_sol is not None:
        raw_torso_deg = angle_deg_facing(hip, sh_sol, facing) + math.degrees(
            math.atan2(sh_chest, max(1.0, L_torso - sh_back))
        )
    else:
        raw_torso_deg = 88.0 - (88.0 - min_torso_deg) * p

    target_lock_deg = 88.0
    if p < 0.18:
        w = p / 0.18
        torso_deg = target_lock_deg * (1.0 - w) + raw_torso_deg * w
    else:
        torso_deg = raw_torso_deg

    torso_deg = float(np.clip(torso_deg, min_torso_deg, 89.0))
    rad = math.radians(torso_deg)
    ux, uy = facing * math.cos(rad), -math.sin(rad)
    nx, ny = -facing * uy, facing * ux  # anterior/chest normal

    c7 = (hip[0] + ux * L_torso, hip[1] + uy * L_torso)
    ear = (c7[0] + ux * L_neck, c7[1] + uy * L_neck)
    shoulder = (c7[0] - ux * sh_back + nx * sh_chest, c7[1] - uy * sh_back + ny * sh_chest)
    elbow = ((shoulder[0] + wrist[0]) * 0.5, (shoulder[1] + wrist[1]) * 0.5)

    return {
        "ankle": ankle, "knee": knee, "hip": hip, "c7": c7, "ear": ear,
        "shoulder": shoulder, "elbow": elbow, "wrist": wrist, "torso_deg": torso_deg,
    }


def solve_ideal_squat(
    p: float, facing: int, ankle, midfoot_x: float,
    L_shin: float, L_thigh: float, L_torso: float, L_neck: float,
    sh_back: float, sh_chest: float
):
    """Rigid-body side-view Squat ideal skeleton scaled to actual segment lengths at depth progress p in [0, 1]."""
    p = float(np.clip(p, 0.0, 1.0))
    shin_deg = 2.0 + 26.0 * (p ** 0.95)
    thigh_deg = 2.0 + 88.0 * (p ** 1.02)  # p=1 reaches parallel (horizontal femur)
    sr = math.radians(shin_deg)
    tr = math.radians(thigh_deg)
    knee = (ankle[0] + facing * L_shin * math.sin(sr), ankle[1] - L_shin * math.cos(sr))
    hip = (knee[0] - facing * L_thigh * math.sin(tr), knee[1] - L_thigh * math.cos(tr))

    # Torso leans forward so shoulder/bar tracks vertically over midfoot_x
    dx_bar = facing * (midfoot_x - hip[0])
    cos_t = float(np.clip(dx_bar / max(1.0, L_torso), math.cos(math.radians(88.0)), math.cos(math.radians(45.0))))
    torso_deg = float(np.clip(math.degrees(math.acos(cos_t)), 46.0, 88.0))
    rad = math.radians(torso_deg)
    ux, uy = facing * math.cos(rad), -math.sin(rad)
    nx, ny = -facing * uy, facing * ux

    c7 = (hip[0] + ux * L_torso, hip[1] + uy * L_torso)
    ear = (c7[0] + ux * L_neck, c7[1] + uy * L_neck)
    shoulder = (c7[0] - ux * sh_back + nx * sh_chest, c7[1] - uy * sh_back + ny * sh_chest)
    wrist = (midfoot_x, c7[1] + 0.08 * L_torso)
    elbow = (shoulder[0] - facing * 0.12 * L_torso, shoulder[1] + 0.25 * L_torso)

    return {
        "ankle": ankle, "knee": knee, "hip": hip, "c7": c7, "ear": ear,
        "shoulder": shoulder, "elbow": elbow, "wrist": wrist, "torso_deg": torso_deg,
    }


def solve_ideal_pushup(act: dict):
    """Straight plank line reference between actual ankle and shoulder/C7."""
    ank = np.array(act["ankle"], dtype=float)
    sh = np.array(act["shoulder"], dtype=float)
    c7 = np.array(act["c7"], dtype=float)
    v = c7 - ank
    L = max(1.0, float(np.linalg.norm(v)))
    u = v / L
    # Project hip and knee onto the ankle -> c7 rigid line
    hip_t = float(np.dot(np.array(act["hip"]) - ank, u))
    kne_t = float(np.dot(np.array(act["knee"]) - ank, u))
    L_neck = float(np.linalg.norm(np.array(act["ear"]) - c7))
    return {
        "ankle": tuple(ank),
        "knee": tuple(ank + u * kne_t),
        "hip": tuple(ank + u * hip_t),
        "c7": tuple(c7),
        "ear": tuple(c7 + u * L_neck),
        "shoulder": tuple(sh),
        "elbow": act["elbow"],
        "wrist": act["wrist"],
    }


def draw_dashed_line_cv(cv2, img, p1, p2, color, thickness: int = 2, dash: int = 12, gap: int = 8):
    x1, y1 = p1
    x2, y2 = p2
    L = math.hypot(x2 - x1, y2 - y1)
    if L < 1e-3:
        return
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    pos = 0.0
    while pos < L:
        end = min(pos + dash, L)
        a = (int(round(x1 + ux * pos)), int(round(y1 + uy * pos)))
        b = (int(round(x1 + ux * end)), int(round(y1 + uy * end)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        pos += dash + gap


def draw_skeleton_cv(cv2, img, sk: dict, color, dashed: bool = False, thick: int = 4, r: int = 6):
    pairs = [
        ("ankle", "knee"), ("knee", "hip"), ("hip", "c7"), ("c7", "ear"),
        ("c7", "shoulder"), ("shoulder", "elbow"), ("elbow", "wrist"),
    ]
    if "heel" in sk and "toe" in sk:
        pairs += [("heel", "ankle"), ("ankle", "toe")]
    for a, b in pairs:
        p1, p2 = sk[a], sk[b]
        if dashed:
            draw_dashed_line_cv(cv2, img, p1, p2, color, thickness=thick, dash=11, gap=7)
        else:
            cv2.line(img, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1]))), color, thick, cv2.LINE_AA)
    for k in ["ankle", "knee", "hip", "c7", "ear", "shoulder", "elbow", "wrist"]:
        pt = (int(round(sk[k][0])), int(round(sk[k][1])))
        cv2.circle(img, pt, r + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, pt, r, color, -1, cv2.LINE_AA)


def process_video(args):
    import cv2

    mode = "conventional" if args.mode == "deadlift" else args.mode
    in_path = os.path.abspath(args.input)
    out_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    stem = str(Path(out_path).with_suffix(""))
    preview_path = args.preview or f"{stem}_preview.jpg"
    stats_path = args.stats or f"{stem}_stats.json"
    npz_path = args.cache or f"{stem}_kpts.npz"
    label_title = args.title or DEFAULT_TITLES.get(mode, DEFAULT_TITLES["general"])

    t0 = time.time()
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {in_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    t_start = args.start if args.start is not None else 0.0
    t_end = args.end if args.end is not None else (total_frames / fps)
    f_start = max(0, int(round(t_start * fps)))
    f_end = min(total_frames - 1, int(round(t_end * fps)))
    roi = parse_roi(args.roi, W, H)
    rx0, ry0, rx1, ry1 = roi
    x_min_frac, x_max_frac = [float(x) for x in args.x_range.split(",")]
    print(f"=== Processing {in_path} [{mode}] ({t_start:.1f}s -> {t_end:.1f}s) ===", flush=True)
    print(f"Video {W}x{H} @ {fps:.2f}fps | frames {f_start}..{f_end} ({f_end - f_start + 1}) | ROI={roi}", flush=True)

    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    raw_frames = []
    for _ in range(f_start, f_end + 1):
        ok, frame = cap.read()
        if not ok:
            break
        raw_frames.append(frame)
    cap.release()
    N = len(raw_frames)
    if N < 10:
        raise RuntimeError(f"Too few frames decoded ({N}) from {in_path}")

    if os.path.exists(npz_path) and not args.force_infer:
        data = np.load(npz_path)
        all_kpts = data["kpts"][:N]
        all_scores = data["scores"][:N]
        if len(all_kpts) != N:
            print(f"Cache length mismatch ({len(all_kpts)} != {N}); re-running inference...", flush=True)
            all_kpts = None
        else:
            print(f"Loaded cached keypoints from {npz_path}: {N} frames ({time.time() - t0:.1f}s)", flush=True)
    else:
        all_kpts = None

    if all_kpts is None:
        from rtmlib import BodyWithFeet, PoseTracker

        tracker = PoseTracker(
            BodyWithFeet,
            det_frequency=args.det_freq,
            tracking=False,
            mode=args.rtm_mode,
            backend="onnxruntime",
            device=args.device,
        )
        kpts_list, scores_list = [], []
        prev_state = None
        for idx_f, frame in enumerate(raw_frames):
            roi_frame = frame[ry0:ry1, rx0:rx1]
            kpts_r, scores = tracker(roi_frame)
            if kpts_r is not None and len(kpts_r) > 0:
                kpts = kpts_r.copy()
                kpts[:, :, 0] += rx0
                kpts[:, :, 1] += ry0
            else:
                kpts = kpts_r
            kp, sc, prev_state = select_lifter(kpts, scores, prev_state, W, H, x_min_frac, x_max_frac)
            if kp is None:
                if kpts_list:
                    kp = kpts_list[-1].copy()
                    sc = np.zeros(26, dtype=float)
                else:
                    kp = np.zeros((26, 2), dtype=float)
                    sc = np.zeros(26, dtype=float)
            kpts_list.append(kp)
            scores_list.append(sc)
            if (idx_f + 1) % 300 == 0:
                print(f"  Inferenced {idx_f + 1}/{N} frames ({time.time() - t0:.1f}s)", flush=True)
        all_kpts = np.array(kpts_list, dtype=float)
        all_scores = np.array(scores_list, dtype=float)
        np.savez_compressed(npz_path, kpts=all_kpts, scores=all_scores, fps=fps, f_start=f_start)
        print(f"Inference done: {N} frames in {time.time() - t0:.1f}s (cached -> {npz_path})", flush=True)

    # Detect camera-facing side & facing direction
    side, facing = detect_side_and_facing(all_kpts, all_scores, args.side, args.facing)
    if side == "right":
        idx_map = {
            "ear": R_EAR, "c7": NECK, "shoulder": R_SH, "elbow": R_ELB, "wrist": R_WRI,
            "hip": R_HIP, "pelvis": PELVIS, "knee": R_KNE, "ankle": R_ANK, "heel": R_HEEL, "toe": R_TOE,
        }
        opp_wrist, opp_ear = L_WRI, L_EAR
    else:
        idx_map = {
            "ear": L_EAR, "c7": NECK, "shoulder": L_SH, "elbow": L_ELB, "wrist": L_WRI,
            "hip": L_HIP, "pelvis": PELVIS, "knee": L_KNE, "ankle": L_ANK, "heel": L_HEEL, "toe": L_TOE,
        }
        opp_wrist, opp_ear = R_WRI, R_EAR

    # Smooth anatomical joints with occlusion fallbacks
    joints_raw = {}
    for name, idx in idx_map.items():
        arr = all_kpts[:, idx, :].copy()
        sc = all_scores[:, idx].copy()
        if name == "wrist":
            ow, osc = all_kpts[:, opp_wrist, :], all_scores[:, opp_wrist]
            both = (sc > 0.4) & (osc > 0.4)
            if both.sum() > 10:
                off = np.median(arr[both] - ow[both], axis=0)
                bad = (sc < 0.30) & (osc > 0.35)
                arr[bad] = ow[bad] + off
                sc[bad] = osc[bad] * 0.8
        elif name == "ear":
            oe, oesc = all_kpts[:, opp_ear, :], all_scores[:, opp_ear]
            bad = (sc < 0.25) & (oesc > 0.35)
            arr[bad] = oe[bad]
            sc[bad] = oesc[bad] * 0.85
        joints_raw[name] = smooth_series(arr, sc, min_conf=0.28, win=9, poly=2)

    # Planted active lifting window
    ank_x = joints_raw["ankle"][:, 0]
    ank_med = float(np.median(ank_x[int(N * 0.2):int(N * 0.85)]))
    planted = np.abs(ank_x - ank_med) < max(28.0, 0.04 * W)
    planted_idx = np.where(planted)[0]
    if len(planted_idx) < 30:
        planted_idx = np.arange(int(N * 0.10), int(N * 0.90))
    i_lift_start, i_lift_end = int(planted_idx[0]), int(planted_idx[-1])

    def seg_len(a: str, b: str) -> float:
        d = np.linalg.norm(joints_raw[b][planted_idx] - joints_raw[a][planted_idx], axis=1)
        return float(np.median(d))

    L_shin = seg_len("ankle", "knee")
    L_thigh = seg_len("knee", "hip")
    L_torso = seg_len("hip", "c7")
    L_neck = seg_len("c7", "ear")
    L_arm = seg_len("shoulder", "wrist")
    px_per_cm = max(0.5, L_shin / args.tibia_cm)

    # Bar/shoulder-to-midfoot offsets are only meaningful from a near-perpendicular side view
    sep_ratio = lateral_separation_ratio(all_kpts, all_scores, planted_idx, L_shin) if mode != "pushup" else None
    if args.view == "auto":
        oblique = sep_ratio is not None and sep_ratio > OBLIQUE_SEP_RATIO
    else:
        oblique = args.view == "oblique"
    if oblique:
        print(
            f"NOTE: oblique camera (left/right leg separation = {sep_ratio if sep_ratio is None else round(sep_ratio, 2)} shin lengths). "
            "Bar/midfoot offset is not judged; depth and torso angles are approximate. Override with --view side.",
            flush=True,
        )

    # Guard against bumper-plate occlusion pulling wrist onto plate rim during straight-arm pulls
    if mode in ("conventional", "rdl") and L_arm > 30.0:
        sh_arr = joints_raw["shoulder"]
        el_arr = joints_raw["elbow"]
        wr_arr = joints_raw["wrist"].copy()
        wr_sc = all_scores[:, idx_map["wrist"]].copy()
        upper_v = el_arr - sh_arr
        upper_l = np.linalg.norm(upper_v, axis=1)
        med_upper = float(np.median(upper_l[planted_idx]))
        med_fore = max(10.0, float(np.median(np.linalg.norm(wr_arr[planted_idx] - el_arr[planted_idx], axis=1))))
        ratio = float(np.clip(med_fore / max(10.0, med_upper), 0.72, 1.15))
        arm_l = np.linalg.norm(wr_arr - sh_arr, axis=1)
        proj_wr = el_arr + upper_v * ratio
        dev = np.linalg.norm(wr_arr - proj_wr, axis=1)
        bad_wr = (upper_l > med_upper * 0.55) & (
            (arm_l > L_arm * 1.24) | (arm_l < L_arm * 0.68) | ((dev > L_arm * 0.30) & (wr_sc < 0.75))
        )
        if bad_wr.any():
            wr_arr[bad_wr] = proj_wr[bad_wr]
            w_s = min(9, N if N % 2 == 1 else N - 1)
            if w_s >= 5:
                wr_arr[:, 0] = savgol_filter(wr_arr[:, 0], w_s, 2)
                wr_arr[:, 1] = savgol_filter(wr_arr[:, 1], w_s, 2)
            joints_raw["wrist"] = wr_arr
            L_arm = seg_len("shoulder", "wrist")

    # Rigid shoulder offset relative to C7
    sh_backs, sh_chests = [], []
    for i in planted_idx:
        hp, c7p, shp = joints_raw["hip"][i], joints_raw["c7"][i], joints_raw["shoulder"][i]
        v = c7p - hp
        lv = float(np.linalg.norm(v))
        if lv < 15.0:
            continue
        u = v / lv
        n = np.array([-facing * u[1], facing * u[0]])
        rel = shp - c7p
        sh_backs.append(-float(np.dot(rel, u)))
        sh_chests.append(float(np.dot(rel, n)))
    sh_back = float(np.clip(np.median(sh_backs) if sh_backs else 15.0, 4.0, 40.0))
    sh_chest = float(np.clip(np.median(sh_chests) if sh_chests else 16.0, 4.0, 40.0))

    ankle_ref = np.median(joints_raw["ankle"][planted_idx], axis=0)
    heel_ref = np.median(joints_raw["heel"][planted_idx], axis=0)
    toe_ref = np.median(joints_raw["toe"][planted_idx], axis=0)
    raw_midfoot_x = 0.5 * (heel_ref[0] + toe_ref[0])
    lo_mf = ankle_ref[0] + min(0.04 * facing * L_shin, 0.18 * facing * L_shin)
    hi_mf = ankle_ref[0] + max(0.04 * facing * L_shin, 0.18 * facing * L_shin)
    midfoot_x = float(np.clip(raw_midfoot_x, lo_mf, hi_mf))

    # Primary vertical signal for rep detection
    if mode in ("conventional", "rdl"):
        sig_y = joints_raw["wrist"][:, 1]
    elif mode == "squat":
        sig_y = joints_raw["hip"][:, 1]
    elif mode == "pushup":
        sig_y = joints_raw["shoulder"][:, 1]
    else:
        # Pick largest vertical excursion between wrist and hip
        w_span = float(np.percentile(joints_raw["wrist"][planted_idx, 1], 95) - np.percentile(joints_raw["wrist"][planted_idx, 1], 5))
        h_span = float(np.percentile(joints_raw["hip"][planted_idx, 1], 95) - np.percentile(joints_raw["hip"][planted_idx, 1], 5))
        sig_y = joints_raw["wrist"][:, 1] if w_span >= h_span else joints_raw["hip"][:, 1]

    y_top = float(np.percentile(sig_y[planted_idx], 8))
    y_bot = float(np.percentile(sig_y[planted_idx], 95))
    y_span = max(25.0, y_bot - y_top)

    rep_bottoms, _ = find_peaks(sig_y, distance=int(fps * 1.4), prominence=y_span * 0.42)
    rep_tops, _ = find_peaks(-sig_y, distance=int(fps * 1.4), prominence=y_span * 0.42)
    rep_tops = [int(x) for x in rep_tops if i_lift_start <= x <= i_lift_end]
    rep_bottoms = [int(x) for x in rep_bottoms if i_lift_start <= x <= i_lift_end]
    # For deadlift/RDL, count full lockout peaks (avoids counting initial setup grab or final set-down as extra reps!)
    if mode in ("conventional", "rdl"):
        rep_events = rep_tops if rep_tops else rep_bottoms
    else:
        rep_events = rep_bottoms if rep_bottoms else rep_tops

    # Smart vertical crop with generous headroom + top/bottom HUD strips
    all_ys = np.concatenate([joints_raw["ear"][planted_idx, 1], joints_raw["wrist"][planted_idx, 1], joints_raw["ankle"][planted_idx, 1]])
    CROP_Y0 = max(0, int(round(np.percentile(all_ys, 2) - 110)))
    CROP_Y1 = min(H, int(round(np.percentile(all_ys, 98) + 140)))
    crop_h = max(320, (CROP_Y1 - CROP_Y0) // 2 * 2)
    CROP_Y1 = min(H, CROP_Y0 + crop_h)
    crop_h = (CROP_Y1 - CROP_Y0) // 2 * 2
    CROP_Y1 = CROP_Y0 + crop_h

    TOP_H = 140
    BOT_H = 100
    OUT_W = W
    OUT_H = TOP_H + crop_h + BOT_H
    print(
        f"Side={side} facing={facing:+d} | L_shin={L_shin:.1f} L_thigh={L_thigh:.1f} L_torso={L_torso:.1f} "
        f"L_arm={L_arm:.1f} midfoot_x={midfoot_x:.1f} | reps={len(rep_events)} | out={OUT_W}x{OUT_H}",
        flush=True,
    )

    f_title = load_font(22, True)
    f_sub = load_font(15, False)
    f_val = load_font(24, True)
    f_lbl = load_font(14, False)
    f_warn = load_font(18, True)

    tmp_avi = out_path.replace(".mp4", "_raw.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_avi, fourcc, fps, (OUT_W, OUT_H))

    trail = []
    metrics_log = []
    if len(rep_bottoms) >= 2 and len(rep_tops) >= 1:
        preview_indices = [
            max(i_lift_start + 10, rep_bottoms[0] - int(fps * 0.7)),
            rep_bottoms[min(2, len(rep_bottoms) - 1)],
            rep_tops[min(2, len(rep_tops) - 1)],
            rep_bottoms[-1],
        ]
    else:
        preview_indices = [int(N * 0.18), int(N * 0.42), int(N * 0.62), int(N * 0.82)]
    preview_snaps = {}

    for i in range(N):
        frame = raw_frames[i][CROP_Y0:CROP_Y1, :, :].copy()
        canvas = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)
        canvas[:, :] = (28, 18, 12)
        canvas[TOP_H:TOP_H + crop_h, :] = frame

        act = {k: (float(joints_raw[k][i, 0]), float(joints_raw[k][i, 1] - CROP_Y0 + TOP_H)) for k in joints_raw}
        is_active = (i >= i_lift_start) and (i <= i_lift_end)

        torso_ang = angle_deg_facing(act["hip"], act["c7"], facing)
        neck_ang = angle_deg_facing(act["c7"], act["ear"], facing)
        neck_ext = neck_ang - torso_ang
        knee_ang = interior_angle(act["hip"], act["knee"], act["ankle"])
        elbow_ang = interior_angle(act["shoulder"], act["elbow"], act["wrist"])
        body_line_ang = interior_angle(act["ankle"], act["hip"], act["shoulder"])
        depth_cm = (act["hip"][1] - act["knee"][1]) / px_per_cm  # >=0 means hip at/below knee

        ref_pt_bar = act["wrist"] if mode in ("conventional", "rdl", "general") else act["shoulder"]
        bar_off_px = facing * (ref_pt_bar[0] - midfoot_x)
        bar_off_cm = bar_off_px / px_per_cm
        rep_done = sum(1 for t in rep_events if t <= i)
        p_prog = float(np.clip((sig_y[i] - y_top) / y_span, 0.0, 1.0))

        # Midfoot plumb line (for standing lifts)
        if mode != "pushup" and not oblique:
            plumb_top = TOP_H + 18
            plumb_bot = min(TOP_H + crop_h - 8, int(round(ankle_ref[1] - CROP_Y0 + TOP_H + 45)))
            draw_dashed_line_cv(cv2, canvas, (midfoot_x, plumb_top), (midfoot_x, plumb_bot), (248, 189, 56), thickness=2, dash=10, gap=8)

        # Ideal Dynamic Target Skeleton + Bar Trail
        if is_active:
            ank_s = (float(ankle_ref[0]), float(ankle_ref[1] - CROP_Y0 + TOP_H))
            idl = None
            if mode in ("conventional", "rdl"):
                idl = solve_ideal_deadlift(
                    mode, p_prog, facing, ank_s, midfoot_x, act["wrist"][1],
                    L_shin, L_thigh, L_torso, L_neck, L_arm, sh_back, sh_chest,
                )
            elif mode == "squat":
                idl = solve_ideal_squat(
                    p_prog, facing, ank_s, midfoot_x, L_shin, L_thigh, L_torso, L_neck, sh_back, sh_chest,
                )
            elif mode == "pushup":
                idl = solve_ideal_pushup(act)

            # Rolling trajectory trail
            trail_pt = ref_pt_bar if mode != "pushup" else act["shoulder"]
            trail.append((int(round(trail_pt[0])), int(round(trail_pt[1]))))
            if len(trail) > 45:
                trail.pop(0)
            for k in range(1, len(trail)):
                alpha = k / len(trail)
                col = (int(40 + 200 * alpha), int(165 + 60 * alpha), 255)
                cv2.line(canvas, trail[k - 1], trail[k], col, max(1, int(3 * alpha)), cv2.LINE_AA)

            if idl is not None:
                draw_skeleton_cv(cv2, canvas, idl, (130, 235, 0), dashed=True, thick=4, r=5)

            if mode != "pushup" and not oblique and abs(bar_off_px) > 6:
                wy = int(round(ref_pt_bar[1]))
                cv2.line(canvas, (int(round(midfoot_x)), wy), (int(round(ref_pt_bar[0])), wy), (10, 214, 255), 3, cv2.LINE_AA)

            metrics_log.append({
                "frame": i,
                "t": round((f_start + i) / fps, 3),
                "p": round(p_prog, 3),
                "torso_deg": round(torso_ang, 1),
                "neck_ext_deg": round(neck_ext, 1),
                "knee_deg": round(knee_ang, 1),
                "elbow_deg": round(elbow_ang, 1),
                "body_line_deg": round(body_line_ang, 1),
                "squat_depth_cm": round(depth_cm, 2),
                "bar_off_cm": round(bar_off_cm, 2),
            })
        else:
            trail.clear()

        # Red solid Actual Pose always on top
        draw_skeleton_cv(cv2, canvas, act, (72, 72, 255), dashed=False, thick=4, r=6)

        # PIL HUD overlay
        pil_im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil_im)
        d.rectangle([0, 0, OUT_W, TOP_H], fill=(12, 18, 32))
        d.line([(0, TOP_H - 1), (OUT_W, TOP_H - 1)], fill=(51, 65, 85), width=2)
        d.text((16, 10), label_title, fill=(248, 250, 252), font=f_title)
        view_note = "  |  斜角拍攝，角度為近似值" if oblique else ""
        d.text((16, 40), f"模型：RTMPose Halpe-26（逐幀 {fps:.0f} fps）  |  時間：{(f_start + i) / fps:04.1f}s{view_note}", fill=(148, 163, 184), font=f_sub)

        is_upright = torso_ang > 72
        off_str = "不判定" if oblique else f"{bar_off_cm:+.1f}cm"
        if mode in ("conventional", "rdl"):
            neck_str = "中立" if is_upright else f"{neck_ext:+.0f}°"
            neck_col = (0, 230, 130) if is_upright else ((255, 85, 85) if (is_active and neck_ext > 16) else ((255, 214, 10) if (is_active and neck_ext > 10) else (0, 230, 130)))
            bar_col = (255, 85, 85) if (is_active and abs(bar_off_cm) > 4.0) else ((255, 214, 10) if (is_active and abs(bar_off_cm) > 2.5) else (0, 230, 130))
            if oblique:
                bar_col = (148, 163, 184)
            cards = [
                ("次數 Rep", f"{rep_done}", (56, 189, 248)),
                ("軀幹角", f"{torso_ang:.0f}°", (248, 250, 252)),
                ("頸椎仰角", neck_str, neck_col),
                ("槓偏離中足", off_str, bar_col),
            ]
        elif mode == "squat":
            dep_col = (0, 230, 130) if depth_cm >= 0 else ((255, 214, 10) if depth_cm >= -3.5 else (248, 250, 252))
            bar_col = (255, 85, 85) if (is_active and abs(bar_off_cm) > 4.5) else ((255, 214, 10) if (is_active and abs(bar_off_cm) > 2.8) else (0, 230, 130))
            if oblique:
                bar_col = (148, 163, 184)
            cards = [
                ("次數 Rep", f"{rep_done}", (56, 189, 248)),
                ("膝關節角", f"{knee_ang:.0f}°", (248, 250, 252)),
                ("軀幹角", f"{torso_ang:.0f}°", (248, 250, 252)),
                ("重心偏離", off_str, bar_col),
            ]
        elif mode == "pushup":
            line_col = (0, 230, 130) if 170 <= body_line_ang <= 186 else ((255, 214, 10) if 162 <= body_line_ang <= 192 else (255, 85, 85))
            elb_col = (0, 230, 130) if elbow_ang <= 95 else (248, 250, 252)
            cards = [
                ("次數 Rep", f"{rep_done}", (56, 189, 248)),
                ("手肘角", f"{elbow_ang:.0f}°", elb_col),
                ("身體直線", f"{body_line_ang:.0f}°", line_col),
                ("頸椎角", f"{neck_ext:+.0f}°", (248, 250, 252)),
            ]
        else:
            cards = [
                ("次數 Rep", f"{rep_done}", (56, 189, 248)),
                ("軀幹角", f"{torso_ang:.0f}°", (248, 250, 252)),
                ("膝關節角", f"{knee_ang:.0f}°", (248, 250, 252)),
                ("手肘角", f"{elbow_ang:.0f}°", (248, 250, 252)),
            ]

        cw = (OUT_W - 16 * 2 - 10 * 3) // 4
        for ci, (lbl, val, vcol) in enumerate(cards):
            cx0 = 16 + ci * (cw + 10)
            d.rounded_rectangle([cx0, 66, cx0 + cw, 130], radius=8, fill=(24, 34, 56), outline=(51, 65, 85), width=1)
            d.text((cx0 + 10, 71), lbl, fill=(148, 163, 184), font=f_lbl)
            d.text((cx0 + 10, 92), val, fill=vcol, font=f_val)

        # Bottom coaching bar (pill tags only — zero unsupported emoji glyphs)
        by0 = TOP_H + crop_h
        d.rectangle([0, by0, OUT_W, OUT_H], fill=(12, 18, 32))
        d.line([(0, by0), (OUT_W, by0)], fill=(51, 65, 85), width=2)

        if not is_active:
            tag_lbl, tag_bg, cue, ccol = "移動", (100, 116, 139), "就位 / 收槓移動中", (148, 163, 184)
        elif mode in ("conventional", "rdl"):
            if is_upright:
                if not oblique and abs(bar_off_cm) > 3.5:
                    tag_lbl, tag_bg, cue, ccol = "微調", (255, 214, 10), "頂端無折腰  |  夾臀並將槓收貼大腿", (255, 224, 80)
                else:
                    tag_lbl, tag_bg, cue, ccol = "良好", (0, 230, 130), "鎖定直立穩定（無過度後仰折腰）", (0, 230, 130)
            else:
                warns = []
                if neck_ext > 15:
                    warns.append(f"收下巴！頸椎抬頭 {neck_ext:+.0f}°")
                if not oblique and bar_off_cm > 3.0:
                    warns.append(f"夾腋下！槓偏前 {bar_off_cm:+.1f}cm")
                if mode == "conventional" and torso_ang < 25:
                    warns.append("臀微沉、胸挺起")
                if warns:
                    tag_lbl, tag_bg, cue, ccol = "修正", (255, 85, 85), "  |  ".join(warns), (255, 110, 110)
                elif oblique:
                    tag_lbl, tag_bg, cue, ccol = "追蹤", (56, 189, 248), "斜角拍攝，不判定槓軌跡  |  保持核心撐緊", (203, 213, 225)
                else:
                    tag_lbl, tag_bg, cue, ccol = "良好", (0, 230, 130), "背線與槓軌跡良好！保持核心撐緊", (0, 230, 130)
        elif mode == "squat" and oblique:
            tag_lbl, tag_bg, cue, ccol = "追蹤", (56, 189, 248), "斜角拍攝，不判定重心與深度  |  建議從正側面重拍", (203, 213, 225)
        elif mode == "squat":
            warns = []
            if abs(bar_off_cm) > 4.0:
                warns.append(f"重心偏離中足 {bar_off_cm:+.1f}cm")
            if torso_ang < 38 and p_prog > 0.5:
                warns.append("軀幹過傾，挺胸撐核心")
            if warns:
                tag_lbl, tag_bg, cue, ccol = "修正", (255, 85, 85), "  |  ".join(warns), (255, 110, 110)
            elif p_prog > 0.7 and depth_cm >= 0:
                tag_lbl, tag_bg, cue, ccol = "達標", (0, 230, 130), "已達平行深度！腿推地板穩定起身", (0, 230, 130)
            else:
                tag_lbl, tag_bg, cue, ccol = "良好", (0, 230, 130), "軌跡穩定，保持重心在中足", (0, 230, 130)
        elif mode == "pushup":
            if body_line_ang < 165:
                tag_lbl, tag_bg, cue, ccol = "修正", (255, 85, 85), "臀部勿翹高，核心夾緊成直線", (255, 110, 110)
            elif body_line_ang > 190:
                tag_lbl, tag_bg, cue, ccol = "修正", (255, 85, 85), "核心撐緊避免塌腰！", (255, 110, 110)
            else:
                tag_lbl, tag_bg, cue, ccol = "良好", (0, 230, 130), "身體核心張力穩定，保持動作控制", (0, 230, 130)
        else:
            tag_lbl, tag_bg, cue, ccol = "追蹤", (56, 189, 248), f"軀幹 {torso_ang:.0f}°  |  膝 {knee_ang:.0f}°  |  肘 {elbow_ang:.0f}°", (203, 213, 225)

        tw_pill = int(d.textlength(tag_lbl, font=f_warn))
        d.rounded_rectangle([16, by0 + 10, 16 + tw_pill + 18, by0 + 38], radius=6, fill=tag_bg)
        d.text((25, by0 + 11), tag_lbl, fill=(10, 15, 25), font=f_warn)
        d.text((16 + tw_pill + 28, by0 + 11), cue, fill=ccol, font=f_warn)

        ly = by0 + 52
        legend = [((255, 72, 72), "紅實線：RTMPose 實際骨架")]
        if mode != "general":
            legend.append(((0, 235, 130), "綠虛線：目標理想骨架 (IK)"))
        if mode != "pushup" and not oblique:
            legend.append(((56, 189, 248), "藍虛線：中足垂直線"))
        lx = 18
        for col, txt in legend:
            d.ellipse([lx, ly + 4, lx + 12, ly + 16], fill=col)
            d.text((lx + 18, ly), txt, fill=(203, 213, 225), font=f_lbl)
            lx += int(d.textlength(txt, font=f_lbl)) + 34

        writer.write(cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR))
        if i in preview_indices:
            preview_snaps[i] = pil_im.copy()

    writer.release()

    # Re-encode to H.264 MP4 preserving trimmed audio when ffmpeg (native or WSL) is available
    def _win_to_wsl(p: str) -> str:
        p_abs = os.path.abspath(p)
        m = re.match(r"^([A-Za-z]):[\\/](.*)$", p_abs)
        if not m:
            return p_abs.replace("\\", "/")
        return f"/mnt/{m.group(1).lower()}/{m.group(2).replace(chr(92), '/')}"

    ffmpeg = args.ffmpeg or shutil.which("ffmpeg")
    use_wsl_ff = False
    if not ffmpeg and os.name == "nt" and shutil.which("wsl"):
        try:
            subprocess.run(["wsl", "which", "ffmpeg"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            use_wsl_ff = True
        except Exception:
            use_wsl_ff = False

    if ffmpeg or use_wsl_ff:
        cmd = ["wsl", "ffmpeg"] if use_wsl_ff else [ffmpeg]
        t_arg = _win_to_wsl(tmp_avi) if use_wsl_ff else tmp_avi
        i_arg = _win_to_wsl(in_path) if use_wsl_ff else in_path
        o_arg = _win_to_wsl(out_path) if use_wsl_ff else out_path
        cmd += ["-y", "-i", t_arg]
        if not args.no_audio:
            cmd += ["-ss", f"{t_start:.3f}", "-t", f"{(N / fps):.3f}", "-i", i_arg, "-map", "0:v:0", "-map", "1:a:0?"]
        cmd += [
            "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
        ]
        if not args.no_audio:
            cmd += ["-c:a", "aac", "-b:a", "96k"]
        cmd += ["-movflags", "+faststart", o_arg]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(tmp_avi):
            os.remove(tmp_avi)
    else:
        os.replace(tmp_avi, out_path)
        print("WARNING: ffmpeg not found on PATH or WSL; saved raw mp4v video without audio re-mux.", flush=True)

    # Save 4-panel horizontal QA preview strip
    snaps = [preview_snaps[k] for k in sorted(preview_snaps.keys())]
    if snaps:
        sw = 360
        sh = int(round(sw * OUT_H / OUT_W))
        strip = Image.new("RGB", (sw * len(snaps), sh), (12, 18, 32))
        for idx_s, im_s in enumerate(snaps):
            strip.paste(im_s.resize((sw, sh), Image.Resampling.LANCZOS), (idx_s * sw, 0))
        strip.save(preview_path, quality=90)

    # Quantitative summary telemetry
    bottom_frames = [m for m in metrics_log if m["p"] > 0.70]
    summary = {
        "input": in_path,
        "output": out_path,
        "preview": preview_path,
        "mode": mode,
        "camera_side": side,
        "facing": facing,
        "frames": N,
        "fps": round(fps, 2),
        "reps_detected": len(rep_events),
        "rep_timestamps_sec": [round((f_start + x) / fps, 2) for x in rep_events],
        "segment_lengths_px": {
            "shin": round(L_shin, 1), "thigh": round(L_thigh, 1),
            "torso": round(L_torso, 1), "neck": round(L_neck, 1), "arm": round(L_arm, 1),
        },
        "bottom_avg_torso_deg": round(float(np.mean([m["torso_deg"] for m in bottom_frames])), 1) if bottom_frames else None,
        "bottom_avg_neck_ext_deg": round(float(np.mean([m["neck_ext_deg"] for m in bottom_frames])), 1) if bottom_frames else None,
        "bottom_max_neck_ext_deg": round(float(np.max([m["neck_ext_deg"] for m in bottom_frames])), 1) if bottom_frames else None,
        "bottom_min_knee_deg": round(float(np.min([m["knee_deg"] for m in bottom_frames])), 1) if bottom_frames else None,
        "bottom_min_elbow_deg": round(float(np.min([m["elbow_deg"] for m in bottom_frames])), 1) if bottom_frames else None,
        "bottom_avg_bar_off_cm": round(float(np.mean([m["bar_off_cm"] for m in bottom_frames])), 2) if bottom_frames else None,
        "bottom_max_bar_off_cm": round(float(np.max([m["bar_off_cm"] for m in bottom_frames])), 2) if bottom_frames else None,
        "overall_bar_horiz_range_cm": round(
            float(np.percentile([m["bar_off_cm"] for m in metrics_log], 95) - np.percentile([m["bar_off_cm"] for m in metrics_log], 5)), 2
        ) if metrics_log else None,
    }
    if mode == "squat" and bottom_frames:
        summary["bottom_max_squat_depth_cm"] = round(float(np.max([m["squat_depth_cm"] for m in bottom_frames])), 2)
    if mode != "pushup":
        summary["camera_view"] = "oblique" if oblique else "side"
        summary["leg_separation_ratio"] = None if sep_ratio is None else round(sep_ratio, 2)
        if oblique:
            # Keep raw projections for same-setup comparisons, but never as coaching metrics
            keys = ("bottom_avg_bar_off_cm", "bottom_max_bar_off_cm", "overall_bar_horiz_range_cm")
            summary["raw_2d_unreliable"] = {k: summary[k] for k in keys}
            summary.update({k: None for k in keys})
    if mode == "pushup" and metrics_log:
        summary["min_body_line_deg"] = round(float(np.min([m["body_line_deg"] for m in metrics_log])), 1)
        summary["max_body_line_deg"] = round(float(np.max([m["body_line_deg"] for m in metrics_log])), 1)

    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"DONE {out_path} in {time.time() - t0:.1f}s\n{json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)


def build_parser():
    p = argparse.ArgumentParser(description="Full-video RTMPose Halpe-26 fitness exercise pose & IK target analyzer")
    p.add_argument("--input", required=True, help="Input 720p/1080p MP4/MOV video path")
    p.add_argument("--output", required=True, help="Output annotated MP4 path")
    p.add_argument("--mode", default="conventional", choices=["conventional", "deadlift", "rdl", "squat", "pushup", "general"], help="Exercise analysis & IK mode")
    p.add_argument("--title", default=None, help="Header title on HUD bar")
    p.add_argument("--start", type=float, default=None, help="Trim start time in seconds")
    p.add_argument("--end", type=float, default=None, help="Trim end time in seconds")
    p.add_argument("--roi", default=None, help="Subject ROI crop x0,y0,x1,y1 (normalized 0..1 or pixels) for ~3x faster inference")
    p.add_argument("--x-range", default="0.15,0.88", help="Normalized horizontal bounds min,max to filter background gym-goers")
    p.add_argument("--side", default="auto", choices=["auto", "right", "left"], help="Camera-facing side of the lifter")
    p.add_argument("--facing", type=int, default=None, choices=[-1, 1], help="Override facing direction (+1 right, -1 left)")
    p.add_argument("--view", default="auto", choices=["auto", "side", "oblique"], help="Camera view; 'oblique' disables bar/midfoot offset judgement (default: auto-detect)")
    p.add_argument("--det-freq", type=int, default=15, help="Person detector interval in frames (default: 15)")
    p.add_argument("--rtm-mode", default="balanced", choices=["lightweight", "balanced", "performance"], help="rtmlib speed/accuracy preset")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"], help="ONNX Runtime device (default: cpu)")
    p.add_argument("--tibia-cm", type=float, default=42.0, help="Lifter tibia length in cm for pixel-to-cm calibration")
    p.add_argument("--preview", default=None, help="Output path for 4-panel QA preview strip JPG")
    p.add_argument("--stats", default=None, help="Output path for JSON telemetry summary")
    p.add_argument("--cache", default=None, help="Path to .npz keypoint cache (reused automatically if present)")
    p.add_argument("--force-infer", action="store_true", help="Ignore existing .npz cache and re-run RTMPose inference")
    p.add_argument("--no-audio", action="store_true", help="Do not mux audio into output MP4")
    p.add_argument("--ffmpeg", default=None, help="Explicit path to ffmpeg executable")
    return p


if __name__ == "__main__":
    process_video(build_parser().parse_args())
