#!/usr/bin/env python3
"""
High-resolution keyframe Actual vs. Target Ideal Pose renderer & multi-panel poster generator.
Designed to complement 2D pose models by rendering Catmull-Rom curved spines (hip -> lumbar -> thoracic -> C7),
anatomically proportioned straight-spine ideal overlays, midfoot plumb lines, correction arrows, and callout badges.
"""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Standard RGBA palette
COLORS = {
    "red": (255, 72, 72, 240),
    "red_glow": (255, 50, 50, 110),
    "red_node": (255, 90, 90, 255),
    "green": (0, 235, 130, 240),
    "green_glow": (0, 235, 130, 100),
    "green_node": (110, 255, 180, 255),
    "blue": (56, 189, 248, 220),
    "yellow": (255, 214, 10, 245),
    "dark_bg": (14, 20, 34, 225),
    "card_bg": (15, 23, 42, 215),
    "white": (248, 250, 252, 255),
    "muted": (203, 213, 225, 255),
}


def resolve_color(c):
    if isinstance(c, str):
        return COLORS.get(c.lower(), COLORS["white"])
    return tuple(c)


def fnt(size: int, bold: bool = True):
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


def catmull_rom(pts, n_seg: int = 16):
    if len(pts) < 3:
        return pts
    ext = [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = [np.array(p, dtype=float) for p in ext[i - 1:i + 3]]
        for t in np.linspace(0, 1, n_seg, endpoint=False):
            t2, t3 = t * t, t * t * t
            pt = 0.5 * (
                (2 * p1)
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
            )
            out.append((float(pt[0]), float(pt[1])))
    out.append(tuple(pts[-1]))
    return out


def draw_polyline(d, pts, color, width: int, glow_color=None, dashed: bool = False, dash_len: int = 16, gap_len: int = 11):
    if not dashed:
        if glow_color:
            d.line(pts, fill=glow_color, width=width + 8, joint="curve")
        d.line(pts, fill=color, width=width, joint="curve")
        return
    acc = 0.0
    drawing = True
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        seg_len = math.hypot(x2 - x1, y2 - y1)
        if seg_len < 1e-6:
            continue
        ux, uy = (x2 - x1) / seg_len, (y2 - y1) / seg_len
        pos = 0.0
        while pos < seg_len:
            limit = dash_len if drawing else gap_len
            step = min(limit - acc, seg_len - pos)
            if drawing:
                a = (x1 + ux * pos, y1 + uy * pos)
                b = (x1 + ux * (pos + step), y1 + uy * (pos + step))
                if glow_color:
                    d.line([a, b], fill=glow_color, width=width + 6)
                d.line([a, b], fill=color, width=width)
            pos += step
            acc += step
            if acc >= limit - 1e-6:
                acc = 0.0
                drawing = not drawing


def draw_joint(d, p, fill, r: int = 8, border=(255, 255, 255, 240)):
    x, y = p
    d.ellipse([x - r - 2, y - r - 2, x + r + 2, y + r + 2], fill=border)
    d.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def draw_arrow(d, p1, p2, color=COLORS["yellow"], width: int = 6, head: int = 18, shrink_start: int = 12, shrink_end: int = 14):
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    L = math.hypot(dx, dy)
    if L < shrink_start + shrink_end + 8:
        return
    ux, uy = dx / L, dy / L
    s = (p1[0] + ux * shrink_start, p1[1] + uy * shrink_start)
    e = (p2[0] - ux * shrink_end, p2[1] - uy * shrink_end)
    base = (e[0] - ux * head, e[1] - uy * head)
    px, py = -uy, ux
    left = (base[0] + px * (head * 0.55), base[1] + py * (head * 0.55))
    right = (base[0] - px * (head * 0.55), base[1] - py * (head * 0.55))
    d.line([s, base], fill=(0, 0, 0, 170), width=width + 4)
    d.polygon([e, left, right], fill=(0, 0, 0, 170))
    d.line([s, base], fill=color, width=width)
    d.polygon([e, left, right], fill=color)


def draw_callout(d, box_xy, title: str, sub: str, target_pt, accent, font_t, font_s):
    bx, by = box_xy
    pad_x, pad_y = 14, 10
    tw1 = d.textlength(title, font=font_t)
    tw2 = d.textlength(sub, font=font_s) if sub else 0
    w = int(max(tw1, tw2) + pad_x * 2 + 8)
    h = int((26 if sub else 0) + 30 + pad_y * 2)
    rect = [bx, by, bx + w, by + h]

    cx = bx + w if target_pt[0] > bx + w else (bx if target_pt[0] < bx else bx + w / 2)
    cy = by + h / 2
    if target_pt[1] > by + h and bx <= target_pt[0] <= bx + w:
        cy = by + h
    elif target_pt[1] < by and bx <= target_pt[0] <= bx + w:
        cy = by

    d.line([(cx, cy), target_pt], fill=(0, 0, 0, 180), width=5)
    d.line([(cx, cy), target_pt], fill=accent, width=3)
    d.ellipse([target_pt[0] - 5, target_pt[1] - 5, target_pt[0] + 5, target_pt[1] + 5], fill=accent)
    d.rounded_rectangle(rect, radius=10, fill=COLORS["card_bg"], outline=accent, width=2)
    d.rounded_rectangle([bx, by, bx + 6, by + h], radius=3, fill=accent)
    d.text((bx + pad_x + 4, by + pad_y - 2), title, fill=COLORS["white"], font=font_t)
    if sub:
        d.text((bx + pad_x + 4, by + pad_y + 28), sub, fill=COLORS["muted"], font=font_s)


def draw_skeleton(d, sk: dict, color_line, color_glow, color_node, dashed: bool = False, show_bar: bool = True, r: int = 8):
    if all(k in sk for k in ("hip", "lumbar", "thoracic", "c7")):
        spine_pts = [sk["hip"], sk["lumbar"], sk["thoracic"], sk["c7"]]
        draw_polyline(d, catmull_rom(spine_pts, n_seg=14), color_line, width=7, glow_color=color_glow, dashed=dashed)
    elif "hip" in sk and "c7" in sk:
        draw_polyline(d, [sk["hip"], sk["c7"]], color_line, width=7, glow_color=color_glow, dashed=dashed)
    if "c7" in sk and "ear" in sk:
        draw_polyline(d, [sk["c7"], sk["ear"]], color_line, width=6, glow_color=color_glow, dashed=dashed)
    if all(k in sk for k in ("hip", "knee", "ankle")):
        draw_polyline(d, [sk["hip"], sk["knee"], sk["ankle"]], color_line, width=7, glow_color=color_glow, dashed=dashed)
    if all(k in sk for k in ("heel", "ankle", "toe")):
        draw_polyline(d, [sk["heel"], sk["ankle"], sk["toe"]], color_line, width=5, dashed=dashed)
    if "c7" in sk and "shoulder" in sk:
        draw_polyline(d, [sk["c7"], sk["shoulder"]], color_line, width=5, dashed=dashed)
    if all(k in sk for k in ("shoulder", "elbow", "wrist")):
        draw_polyline(d, [sk["shoulder"], sk["elbow"], sk["wrist"]], color_line, width=6, glow_color=color_glow, dashed=dashed)

    for k in ["ear", "c7", "shoulder", "hip", "knee", "ankle", "elbow", "wrist"]:
        if k in sk:
            draw_joint(d, sk[k], color_node, r=r if k != "elbow" else r - 2)
    for k in ["lumbar", "thoracic"]:
        if k in sk:
            draw_joint(d, sk[k], color_node, r=r - 3)
    if show_bar and "wrist" in sk:
        wx, wy = sk["wrist"]
        d.ellipse([wx - 14, wy - 14, wx + 14, wy + 14], outline=color_line, width=3)


def make_straight_spine_pose(
    ankle, knee, hip, torso_deg: float, L_torso: float, L_neck: float,
    sh_back: float, sh_chest: float, wrist, facing: int = 1
) -> dict:
    rad = math.radians(torso_deg)
    ux, uy = facing * math.cos(rad), -math.sin(rad)
    nx, ny = -facing * uy, facing * ux
    lumbar = (hip[0] + ux * L_torso * 0.33, hip[1] + uy * L_torso * 0.33)
    thoracic = (hip[0] + ux * L_torso * 0.67, hip[1] + uy * L_torso * 0.67)
    c7 = (hip[0] + ux * L_torso, hip[1] + uy * L_torso)
    ear = (c7[0] + ux * L_neck, c7[1] + uy * L_neck)
    shoulder = (c7[0] - ux * sh_back + nx * sh_chest, c7[1] - uy * sh_back + ny * sh_chest)
    elbow = ((shoulder[0] + wrist[0]) * 0.5, (shoulder[1] + wrist[1]) * 0.5)
    return {
        "ankle": tuple(ankle), "knee": tuple(knee), "hip": tuple(hip),
        "lumbar": lumbar, "thoracic": thoracic, "c7": c7, "ear": ear,
        "shoulder": shoulder, "elbow": elbow, "wrist": tuple(wrist),
    }


def render_panel(panel_cfg: dict) -> Image.Image:
    base = Image.open(panel_cfg["image"]).convert("RGBA")
    W, H = base.size
    TOP_H = 96
    footer_lines = panel_cfg.get("footer_lines", [])
    BOT_H = max(56, 20 + 37 * len(footer_lines))
    canvas = Image.new("RGBA", (W, H + TOP_H + BOT_H), (15, 23, 42, 255))
    canvas.paste(base, (0, TOP_H))

    actual = {k: tuple(v) for k, v in panel_cfg["actual"].items()}
    if "ideal" in panel_cfg and panel_cfg["ideal"]:
        ideal = {k: tuple(v) for k, v in panel_cfg["ideal"].items()}
    elif "ideal_params" in panel_cfg:
        ideal = make_straight_spine_pose(**panel_cfg["ideal_params"])
    else:
        ideal = {}

    def sh(p):
        return (p[0], p[1] + TOP_H)

    act_s = {k: sh(v) for k, v in actual.items()}
    idl_s = {k: sh(v) for k, v in ideal.items()}

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # 1. Midfoot vertical plumb line
    midfoot_x = panel_cfg.get("midfoot_x")
    if midfoot_x is not None and "ankle" in act_s:
        plumb_top = TOP_H + 60
        plumb_bot = min(TOP_H + H - 8, act_s["ankle"][1] + 55)
        draw_polyline(d, [(midfoot_x, plumb_top), (midfoot_x, plumb_bot)], COLORS["blue"], width=4, dashed=True, dash_len=14, gap_len=10)
        f_tag = fnt(17, True)
        tag_txt = panel_cfg.get("plumb_label", "中足重心垂直線")
        tw = d.textlength(tag_txt, font=f_tag)
        tx = min(max(12, midfoot_x - tw / 2 - 8), W - tw - 24)
        d.rounded_rectangle([tx, TOP_H + 14, tx + tw + 16, TOP_H + 44], radius=7, fill=(14, 116, 144, 215), outline=COLORS["blue"], width=2)
        d.text((tx + 8, TOP_H + 17), tag_txt, fill=COLORS["white"], font=f_tag)

        if "wrist" in act_s and abs(act_s["wrist"][0] - midfoot_x) >= 12:
            bx = act_s["wrist"][0]
            draw_polyline(d, [(bx, act_s["wrist"][1]), (bx, plumb_bot)], (255, 90, 90, 170), width=3, dashed=True, dash_len=8, gap_len=8)
            d.line([(midfoot_x, plumb_bot - 14), (bx, plumb_bot - 14)], fill=COLORS["yellow"], width=4)

    # 2. Skeletons (Ideal first, Actual on top)
    show_bar = panel_cfg.get("show_bar", True)
    if idl_s:
        draw_skeleton(d, idl_s, COLORS["green"], COLORS["green_glow"], COLORS["green_node"], dashed=True, show_bar=show_bar, r=8)
    if act_s:
        draw_skeleton(d, act_s, COLORS["red"], COLORS["red_glow"], COLORS["red_node"], dashed=False, show_bar=show_bar, r=8)

    # 3. Correction arrows
    for k_from, k_to in panel_cfg.get("arrows", []):
        if k_from in act_s and k_to in idl_s:
            draw_arrow(d, act_s[k_from], idl_s[k_to])

    # 4. Callout cards
    f_ct, f_cs = fnt(20, True), fnt(16, False)
    for c in panel_cfg.get("callouts", []):
        t_src = c.get("source", "actual")
        t_key = c["joint"]
        tpt = act_s[t_key] if t_src == "actual" else idl_s[t_key]
        bx, by = c["box"]
        draw_callout(d, (bx, by + TOP_H), c["title"], c.get("sub", ""), tpt, resolve_color(c.get("color", "yellow")), f_ct, f_cs)

    # 5. Top Header Bar
    d.rectangle([0, 0, W, TOP_H], fill=(12, 18, 32, 255))
    d.line([(0, TOP_H - 1), (W, TOP_H - 1)], fill=(51, 65, 85, 255), width=2)
    d.text((22, 12), panel_cfg["title"], fill=COLORS["white"], font=fnt(26, True))
    d.text((22, 52), panel_cfg.get("subtitle", ""), fill=COLORS["muted"], font=fnt(18, False))

    lx = W - 295
    d.rounded_rectangle([lx, 14, lx + 135, 44], radius=8, fill=(69, 10, 10, 230), outline=COLORS["red"], width=2)
    d.ellipse([lx + 10, 23, lx + 22, 35], fill=COLORS["red_node"])
    d.text((lx + 28, 17), "目前姿勢", fill=COLORS["white"], font=fnt(18, True))

    lx2 = W - 150
    d.rounded_rectangle([lx2, 14, lx2 + 135, 44], radius=8, fill=(6, 78, 59, 230), outline=COLORS["green"], width=2)
    d.ellipse([lx2 + 10, 23, lx2 + 22, 35], fill=COLORS["green_node"])
    d.text((lx2 + 28, 17), "目標姿勢", fill=COLORS["white"], font=fnt(18, True))

    # 6. Bottom Coaching Strip
    fy0 = TOP_H + H
    d.rectangle([0, fy0, W, fy0 + BOT_H], fill=(12, 18, 32, 255))
    d.line([(0, fy0), (W, fy0)], fill=(51, 65, 85, 255), width=2)
    f_foot, f_foot_b = fnt(20, False), fnt(20, True)
    y_cur = fy0 + 14
    for fl in footer_lines:
        tag, msg, col = fl["tag"], fl["text"], resolve_color(fl.get("color", "white"))
        tw = d.textlength(tag, font=f_foot_b)
        d.rounded_rectangle([20, y_cur, 20 + tw + 18, y_cur + 30], radius=6, fill=col)
        d.text((29, y_cur + 2), tag, fill=(10, 15, 25, 255), font=f_foot_b)
        d.text((20 + tw + 28, y_cur + 2), msg, fill=COLORS["white"], font=f_foot)
        y_cur += 37

    out = Image.alpha_composite(canvas, overlay).convert("RGB")
    out_path = panel_cfg.get("output")
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        out.save(out_path, quality=95)
        print(f"Rendered panel: {out_path} ({out.size})")
    return out


def render_from_spec(spec_path: str):
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    panels = [render_panel(pc) for pc in spec["panels"]]
    poster_path = spec.get("poster_output")
    if poster_path and panels:
        cols = int(spec.get("poster_cols", 2 if len(panels) >= 4 else len(panels)))
        rows = math.ceil(len(panels) / cols)
        target_w = max(im.width for im in panels)
        target_h = max(im.height for im in panels)

        def pad(im):
            if im.size == (target_w, target_h):
                return im
            res = Image.new("RGB", (target_w, target_h), (12, 18, 32))
            res.paste(im, (0, 0))
            return res

        norm = [pad(im) for im in panels]
        GAP = 16
        HEADER_H = 88
        poster = Image.new("RGB", (target_w * cols + GAP * (cols + 1), target_h * rows + GAP * (rows + 1) + HEADER_H), (8, 12, 22))
        dp = ImageDraw.Draw(poster)
        dp.text((28, 16), spec.get("poster_title", "健身動作關鍵 Pose 標記與理想姿勢對照圖"), fill=(248, 250, 252), font=fnt(32, True))
        dp.text(
            (28, 56),
            spec.get("poster_subtitle", "紅線 = 目前實際骨架　｜　綠虛線 = 依實際肢段比例推算的目標理想骨架　｜　藍虛線 = 中足重心垂直線"),
            fill=(148, 163, 184),
            font=fnt(19, False),
        )
        for idx, im in enumerate(norm):
            r, c = divmod(idx, cols)
            poster.paste(im, (GAP + c * (target_w + GAP), HEADER_H + GAP + r * (target_h + GAP)))
        os.makedirs(os.path.dirname(os.path.abspath(poster_path)) or ".", exist_ok=True)
        poster.save(poster_path, quality=92)
        print(f"Saved master poster: {poster_path} ({poster.size})")


def write_example_spec(path: str):
    example = {
        "poster_output": "pose_summary_2x2.png",
        "poster_cols": 2,
        "poster_title": "硬舉動作關鍵 Pose 標記與理想姿勢對照圖",
        "poster_subtitle": "紅線 = 你目前的實際骨架　｜　綠虛線 = 依你實際肢段比例推算的目標理想骨架　｜　藍虛線 = 中足重心垂直線",
        "panels": [
            {
                "image": "frames/setup.png",
                "output": "pose_1_setup.png",
                "title": "1. 起槓前準備 Setup（00:12.6）",
                "subtitle": "最優先修正：避免「圓背起槓」，先撐緊核心、打平脊椎再發力",
                "midfoot_x": 428,
                "actual": {
                    "heel": [396, 795], "ankle": [418, 748], "toe": [460, 782],
                    "knee": [422, 588], "hip": [308, 456], "lumbar": [348, 408],
                    "thoracic": [424, 396], "c7": [488, 412], "ear": [528, 424],
                    "shoulder": [474, 444], "elbow": [468, 558], "wrist": [462, 658],
                },
                "ideal_params": {
                    "ankle": [418, 748], "knee": [444, 590], "hip": [306, 494],
                    "torso_deg": 27.0, "L_torso": 196, "L_neck": 64,
                    "sh_back": 24, "sh_chest": 26, "wrist": [428, 658], "facing": 1,
                },
                "arrows": [["thoracic", "thoracic"], ["ear", "ear"], ["hip", "hip"], ["wrist", "wrist"]],
                "callouts": [
                    {"box": [24, 175], "title": "目前：胸椎＋腰椎明顯圓弧", "sub": "直接起槓容易讓下背吃剪力", "source": "actual", "joint": "lumbar", "color": "red"},
                    {"box": [540, 165], "title": "目標：頭-背-臀一條直線", "sub": "挺胸收下巴，視線看前方地板 2m", "source": "ideal", "joint": "ear", "color": "green"},
                ],
                "footer_lines": [
                    {"tag": "問題", "text": "彎腰握槓後胸腰椎拱起、低頭看腳，且槓鈴落在腳尖上方。", "color": "red"},
                    {"tag": "目標", "text": "吸氣撐腹 → 夾腋下挺胸把背拉平（約 27°）→ 拉緊張力後再離地。", "color": "green"},
                    {"tag": "口訣", "text": "「先拉緊背再拉槓」：起槓前停 1 秒，確定背已經平了才推地板。", "color": "yellow"},
                ],
            }
        ],
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(example, f, ensure_ascii=False, indent=2)
    print(f"Wrote example pose spec to {path}")


def main():
    p = argparse.ArgumentParser(description="Render high-res keyframe actual-vs-ideal pose comparison panels and poster")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--spec", help="Path to JSON pose spec file")
    group.add_argument("--init-example", help="Write a starter JSON pose spec template to this path")
    args = p.parse_args()
    if args.init_example:
        write_example_spec(args.init_example)
    else:
        render_from_spec(args.spec)


if __name__ == "__main__":
    main()
