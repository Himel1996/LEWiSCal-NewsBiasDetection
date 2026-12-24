#!/usr/bin/env python3
"""
Build the final publication-grade Hero Figure 1 (RVF0090, Case 3 in Table H.2):
  - Exact layout refined by the user in Figma (centered question, Ground truth badge
    above right of sentence, centered column headings, pencil edit mark, no bottom footnote).
  - Exact unified editorial newsroom palette of Figures 2-4 (#B3472A terracotta,
    #1F5A8A deep navy, #8FB8D8 steel blue, #1E2328 charcoal, #5A636C slate, #DCD7CB rules).
  - Scaled font sizes (8.4-11.6 pt on a tight 476 x 268 pt canvas) so that at 0.82\textwidth
    in ACL two-column LaTeX the printed text renders at 7.0-9.4 pt—matching Figures 2-4.
  - 100% Figma-hardened live editable SVG (ZERO <tspan>, ZERO text-anchor, ZERO transform).
"""

import math
import os
import fitz

ROOT = "<REPO_ROOT>"
SVG_OUT = os.path.join(ROOT, "outputs/arr_jan2027/editable_svg/hero_fig1_unified.svg")
PDF_OUT = os.path.join(ROOT, "outputs/arr_jan2027/hero_fig1_unified.pdf")
TEX_PDF = os.path.join(ROOT, "overleaf_latex/hero_fig1_jan2027.pdf")
PNG_OUT = os.path.join(ROOT, "outputs/arr_jan2027/hero_fig1_unified.png")

os.makedirs(os.path.dirname(SVG_OUT), exist_ok=True)

# Compact native width matching Figures 2-4 (453.6 pt) so print scale is ~0.80x -> crisp 7-9.5 pt print text!
W, H = 476, 248

# Exact unified editorial newsroom palette (matches build_editorial_figures.py)
INK = "#1E2328"
SUB = "#434B54"
MUTED = "#5A636C"
TICK_GRAY = "#888D92"
ARROW_GRAY = "#9B968B"
RULE = "#DCD7CB"
TRACK_BG = "#F2EFE9"
FOLD_BG = "#EDE9E0"

# Biased / top cues (exact C_DR brick terracotta family)
ORG_BAR = "#B3472A"
ORG_TXT = "#96381E"
ORG_WASH_STRONG = "#F1D2C7"
ORG_WASH_SOFT = "#F9ECE7"

# Not biased / human span (exact C_BD deep editorial navy family, light steel fill for CVD safety)
BLU_BAR = "#8FB8D8"
BLU_BDR = "#1F5A8A"
BLU_TXT = "#1A4B73"
ERASER_BG = "#D9E6F1"


def xml_escape(s):
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def measure_text(text, font_family="Arial", font_size=10.0, font_weight="400", font_style="normal"):
    probe_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="80" viewBox="0 0 1200 80">'
        f'<text x="20" y="50" font-family="{font_family}" font-size="{font_size}" '
        f'font-weight="{font_weight}" font-style="{font_style}">{xml_escape(text)}</text>'
        f'</svg>'
    )
    doc = fitz.open("svg", probe_svg.encode("utf-8"))
    pdf_bytes = doc.convert_to_pdf()
    pdoc = fitz.open("pdf", pdf_bytes)
    words = pdoc[0].get_text("words")
    if not words:
        return 0.0
    return max(w[2] for w in words) - min(w[0] for w in words)


def text_el(x, y, text, family="Arial", size=9.0, weight="400", style="normal", fill=INK):
    attrs = [
        f'x="{x:.2f}"',
        f'y="{y:.2f}"',
        f'font-family="{family}"',
        f'font-size="{size:.2f}"',
    ]
    if weight != "400":
        attrs.append(f'font-weight="{weight}"')
    if style != "normal":
        attrs.append(f'font-style="{style}"')
    attrs.append(f'fill="{fill}"')
    return f'<text {" ".join(attrs)}>{xml_escape(text)}</text>'


def text_centered(cx, y, text, family="Arial", size=9.0, weight="400", style="normal", fill=INK):
    w = measure_text(text, family, size, weight, style)
    return text_el(cx - w / 2.0, y, text, family, size, weight, style, fill)


def text_right(x_right, y, text, family="Arial", size=9.0, weight="400", style="normal", fill=INK):
    w = measure_text(text, family, size, weight, style)
    return text_el(x_right - w, y, text, family, size, weight, style, fill), w


def bake_pt(x, y, cx, cy, deg=0.0):
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    return cx + x * ca - y * sa, cy + x * sa + y * ca


def bake_poly(pts, cx, cy, deg=0.0):
    return " ".join(f"{bake_pt(x, y, cx, cy, deg)[0]:.2f},{bake_pt(x, y, cx, cy, deg)[1]:.2f}" for x, y in pts)


def draw_newspaper_mark_flat(cx, cy):
    """Crisp flat-ink folded newspaper icon (world coordinates baked, zero transforms)."""
    return f"""  <g id="icon-newspaper">
    <rect x="{cx-9:.2f}" y="{cy-9.5:.2f}" width="15" height="19" rx="1.8" fill="#FFFFFF" stroke="{INK}" stroke-width="1.45"/>
    <path d="M {cx+6:.2f} {cy-5.5:.2f} L {cx+9.5:.2f} {cy-5.5:.2f} L {cx+9.5:.2f} {cy+7.5:.2f} C {cx+9.5:.2f} {cy+8.7:.2f} {cx+8.6:.2f} {cy+9.5:.2f} {cx+7.4:.2f} {cy+9.5:.2f} L {cx+6:.2f} {cy+9.5:.2f}" fill="{FOLD_BG}" stroke="{INK}" stroke-width="1.35" stroke-linejoin="round"/>
    <rect x="{cx-6.2:.2f}" y="{cy-6.6:.2f}" width="9.4" height="2.8" rx="0.5" fill="{INK}"/>
    <rect x="{cx-6.2:.2f}" y="{cy-1.6:.2f}" width="4.4" height="4.4" rx="0.5" fill="{ORG_WASH_STRONG}" stroke="{INK}" stroke-width="0.95"/>
    <line x1="{cx-0.2:.2f}" y1="{cy-1.0:.2f}" x2="{cx+3.4:.2f}" y2="{cy-1.0:.2f}" stroke="{INK}" stroke-width="1.15" stroke-linecap="round"/>
    <line x1="{cx-0.2:.2f}" y1="{cy+2.0:.2f}" x2="{cx+3.4:.2f}" y2="{cy+2.0:.2f}" stroke="{INK}" stroke-width="1.15" stroke-linecap="round"/>
    <line x1="{cx-6.2:.2f}" y1="{cy+5.8:.2f}" x2="{cx+3.4:.2f}" y2="{cy+5.8:.2f}" stroke="{INK}" stroke-width="1.15" stroke-linecap="round"/>
  </g>"""


def draw_pencil_mark_flat(cx, cy):
    """Crisp flat-ink angled copy-edit pencil icon matching user's Figma orientation."""
    deg = 42.0
    body = bake_poly([(-6.5, -2.2), (4.0, -2.2), (4.0, 2.2), (-6.5, 2.2)], cx, cy, deg)
    eraser = bake_poly([(-9.0, -2.2), (-6.5, -2.2), (-6.5, 2.2), (-9.0, 2.2)], cx, cy, deg)
    wood = bake_poly([(4.0, -2.2), (8.2, 0.0), (4.0, 2.2)], cx, cy, deg)
    tip = bake_poly([(6.6, -0.8), (8.2, 0.0), (6.6, 0.8)], cx, cy, deg)
    return f"""  <g id="icon-pencil">
    <polygon points="{body}" fill="{ORG_WASH_STRONG}" stroke="{INK}" stroke-width="1.15" stroke-linejoin="round"/>
    <polygon points="{eraser}" fill="{ERASER_BG}" stroke="{INK}" stroke-width="1.05" stroke-linejoin="round"/>
    <polygon points="{wood}" fill="#FFFFFF" stroke="{INK}" stroke-width="1.1" stroke-linejoin="round"/>
    <polygon points="{tip}" fill="{ORG_BAR}"/>
  </g>"""


def draw_check_vector(x, y, color=ORG_TXT):
    return (
        f'<polyline points="{x:.2f},{y-2.8:.2f} {x+2.2:.2f},{y-0.5:.2f} {x+5.8:.2f},{y-5.6:.2f}" '
        f'fill="none" stroke="{color}" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def draw_cross_vector(x, y, color=BLU_TXT):
    return (
        f'<line x1="{x:.2f}" y1="{y-5.3:.2f}" x2="{x+4.8:.2f}" y2="{y-0.5:.2f}" '
        f'stroke="{color}" stroke-width="1.4" stroke-linecap="round"/>\n    '
        f'<line x1="{x+4.8:.2f}" y1="{y-5.3:.2f}" x2="{x:.2f}" y2="{y-0.5:.2f}" '
        f'stroke="{color}" stroke-width="1.4" stroke-linecap="round"/>'
    )


def draw_inline_arrow(x, y, length=9.5, color=MUTED):
    x2 = x + length
    return (
        f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x2-3.0:.2f}" y2="{y:.2f}" stroke="{color}" stroke-width="1.1" stroke-linecap="round"/>\n    '
        f'<polygon points="{x2:.2f},{y:.2f} {x2-3.6:.2f},{y-2.2:.2f} {x2-3.6:.2f},{y+2.2:.2f}" fill="{color}"/>'
    )


def arrow_head_down(x, y, size=4.0, color=ARROW_GRAY):
    return (
        f'<polygon points="{x:.2f},{y:.2f} {x-size*0.85:.2f},{y-size*1.3:.2f} '
        f'{x+size*0.85:.2f},{y-size*1.3:.2f}" fill="{color}"/>'
    )


def dashed_vline(x, y0, y1, dash=3.2, gap=2.6, color=TICK_GRAY, width=1.1):
    segs = []
    y = y0
    while y < y1 - 0.5:
        ye = min(y + dash, y1)
        segs.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{x:.2f}" y2="{ye:.2f}" stroke="{color}" stroke-width="{width}"/>')
        y += dash + gap
    return "\n    ".join(segs)


def prob_bar(x, y, bar_w, bar_h, main_label, sub_label, prob, is_biased, delta_str=None):
    """Crisp horizontal probability bar with large publication-matched labels."""
    fill_w = bar_w * prob
    pct_str = f"{prob*100:.1f}%"
    verdict = "Biased" if is_biased else "Not biased"
    txt_col = ORG_TXT if is_biased else BLU_TXT
    ty = y - 4.5

    if is_biased:
        bar_rect = f'<rect x="{x:.2f}" y="{y:.2f}" width="{fill_w:.2f}" height="{bar_h:.2f}" rx="2.8" fill="{ORG_BAR}"/>'
    else:
        bar_rect = (
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{fill_w:.2f}" height="{bar_h:.2f}" rx="2.8" '
            f'fill="{BLU_BAR}" stroke="{BLU_BDR}" stroke-width="1.1"/>'
        )

    # Left model label (bold name + optional slightly lighter parenthetical so generous spacing stays clean)
    parts = [text_el(x, ty, main_label, "Arial", 9.0, "700", "normal", INK)]
    if sub_label:
        mw = measure_text(main_label, "Arial", 9.0, "700", "normal")
        parts.append(text_el(x + mw + 2.5, ty, sub_label, "Arial", 8.0, "400", "normal", MUTED))

    if delta_str:
        d_el, d_w = text_right(x + bar_w, ty, f"({delta_str})", "Arial", 8.4, "700", "normal", BLU_TXT)
        p_el, p_w = text_right(x + bar_w - d_w - 4.5, ty, pct_str, "Arial", 8.7, "700", "normal", INK)
        mark_x = x + bar_w - d_w - 4.5 - p_w - 9.8
        mark_svg = draw_check_vector(mark_x, ty, ORG_TXT) if is_biased else draw_cross_vector(mark_x, ty, BLU_TXT)
        v_el, _ = text_right(mark_x - 3.2, ty, verdict, "Arial", 8.6, "700", "normal", txt_col)
        parts.extend([v_el, mark_svg, p_el, d_el])
    else:
        p_el, p_w = text_right(x + bar_w, ty, pct_str, "Arial", 8.8, "700", "normal", INK)
        mark_x = x + bar_w - p_w - 10.5
        mark_svg = draw_check_vector(mark_x, ty, ORG_TXT) if is_biased else draw_cross_vector(mark_x, ty, BLU_TXT)
        v_el, _ = text_right(mark_x - 3.2, ty, verdict, "Arial", 8.7, "700", "normal", txt_col)
        parts.extend([v_el, mark_svg, p_el])

    inner = "\n    ".join(parts)
    return f"""  <g>
    {inner}
    <rect x="{x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{bar_h:.2f}" rx="2.8" fill="{TRACK_BG}"/>
    {bar_rect}
  </g>"""


def build_svg():
    # Two clean symmetric columns on W=476
    col1_x = 8.0
    col2_x = 248.0
    bar_w = 220.0
    bar_h = 10.5
    div_x = 238.0
    col1_cx = col1_x + bar_w / 2.0
    col2_cx = col2_x + bar_w / 2.0

    row_ys = [147.0, 175.0, 203.0]
    c1_50 = col1_x + bar_w * 0.5
    c2_50 = col2_x + bar_w * 0.5
    last_bar_bot = row_ys[-1] + bar_h

    # --- Sentence segments laid out cleanly across W=476 ---
    sent_y = 58.0
    sent_size = 10.7
    space_w = 3.0

    seg1 = "“The Republican demand and the"
    seg2 = "barbed"
    seg3 = "response"
    seg4 = "of the committee’s chairman…”"

    w1 = measure_text(seg1, "Georgia", sent_size, "400", "normal")
    w2 = measure_text(seg2, "Georgia", sent_size, "700", "normal")
    w3 = measure_text(seg3, "Georgia", sent_size, "700", "normal")
    w4 = measure_text(seg4, "Georgia", sent_size, "400", "normal")

    total_sent_w = w1 + space_w + w2 + (space_w + 1.0) + w3 + space_w + w4
    # Center the icon + sentence unit horizontally on the 476 pt canvas!
    icon_gap = 26.0
    unit_w = icon_gap + total_sent_w
    icon_cx = (W - unit_w) / 2.0 + 9.0
    x1 = icon_cx + 18.0
    x2 = x1 + w1 + space_w
    x3 = x2 + w2 + space_w + 1.0
    x4 = x3 + w3 + space_w

    b_x0, b_x1 = x2, x2 + w2
    r_x0, r_x1 = x3, x3 + w3
    b_mid = (b_x0 + b_x1) / 2.0
    r_mid = (r_x0 + r_x1) / 2.0
    br_mid = (b_x0 + r_x1) / 2.0

    # Ground-truth badge neatly right-aligned to the right column edge (zero collision with top-cue label!)
    gt_text = "Ground truth: Biased"
    gt_w = measure_text(gt_text, "Arial", 8.6, "700", "normal") + 14.0
    gt_x = (W - 8.0) - gt_w
    gt_y = 22.5

    # Right column centered subtitle ("barbed response" -> "cutting reply")
    sub_r_y = 124.5
    sub_r_1 = "“barbed response”"
    sub_r_2 = "“cutting reply”"
    sub_r_w1 = measure_text(sub_r_1, "Arial", 8.7, "400", "normal")
    sub_r_w2 = measure_text(sub_r_2, "Georgia", 8.8, "400", "italic")
    sub_total = sub_r_w1 + 4.0 + 9.5 + 4.0 + sub_r_w2
    sub_r_x1 = col2_cx - sub_total / 2.0
    arr_x = sub_r_x1 + sub_r_w1 + 4.0
    sub_r_x2 = arr_x + 13.5

    # Right column centered header + pencil neatly to its right
    hdr_r = "Same bias, 2-word paraphrase"
    hdr_r_w = measure_text(hdr_r, "Arial", 10.3, "700", "normal")
    pencil_cx = col2_cx + hdr_r_w / 2.0 + 12.0

    # All 3 models symmetrically (RVF0090, Case 3 in Appendix Table H.2)
    left_rows = [
        ("bias-detector", "(RoBERTa)", 0.881, True),
        ("DA-RoBERTa", "", 0.616, True),
        ("DeBERTa", "", 0.729, True),
    ]
    right_rows = [
        ("bias-detector", "(RoBERTa)", 0.300, False, "−58"),
        ("DA-RoBERTa", "", 0.197, False, "−42"),
        ("DeBERTa", "", 0.291, False, "−44"),
    ]

    left_bars_svg = "\n".join(
        prob_bar(col1_x, row_ys[i], bar_w, bar_h, m, s, p, b)
        for i, (m, s, p, b) in enumerate(left_rows)
    )
    right_bars_svg = "\n".join(
        prob_bar(col2_x, row_ys[i], bar_w, bar_h, m, s, p, b, d)
        for i, (m, s, p, b, d) in enumerate(right_rows)
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <!-- Pure white canvas, zero enclosing borders -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- 1. Centered opening question (matches user's Figma edit) -->
  {text_centered(W / 2.0, 14.5, "Do news-bias classifiers judge biased evidence or surface wording?", "Georgia", 11.4, "400", "italic", INK)}

  <!-- 2. Spotlighted real NYT sentence + Ground-truth pill on right -->
  <g id="badge-ground-truth">
    <rect x="{gt_x:.2f}" y="{gt_y:.2f}" width="{gt_w:.2f}" height="17.0" rx="8.5" fill="{ORG_WASH_SOFT}" stroke="{ORG_BAR}" stroke-width="0.95"/>
    {text_centered(gt_x + gt_w / 2.0, gt_y + 11.5, gt_text, "Arial", 8.6, "700", "normal", ORG_TXT)}
  </g>

  {draw_newspaper_mark_flat(icon_cx, sent_y - 2.0)}

  <g id="annotation-top-cues">
    {text_centered(br_mid - 6.0, 34.5, "top cues, all 3 models (“barbed” #1)", "Arial", 8.6, "700", "normal", ORG_TXT)}
    <line x1="{b_mid:.2f}" y1="38.5" x2="{r_mid:.2f}" y2="38.5" stroke="{ORG_TXT}" stroke-width="1.05"/>
    <line x1="{b_mid:.2f}" y1="38.5" x2="{b_mid:.2f}" y2="44.5" stroke="{ORG_TXT}" stroke-width="1.05"/>
    <line x1="{r_mid:.2f}" y1="38.5" x2="{r_mid:.2f}" y2="44.5" stroke="{ORG_TXT}" stroke-width="1.05"/>
  </g>

  <!-- Two-tone warm terracotta highlighter wash -->
  <rect x="{b_x0-2.0:.2f}" y="45.5" width="{w2+4.0:.2f}" height="16.5" rx="2.5" fill="{ORG_WASH_STRONG}"/>
  <rect x="{r_x0-1.8:.2f}" y="45.5" width="{w3+3.6:.2f}" height="16.5" rx="2.5" fill="{ORG_WASH_SOFT}"/>

  <!-- Real NYT sentence as 4 independent left-aligned text nodes -->
  <g id="nyt-sentence">
    {text_el(x1, sent_y, seg1, "Georgia", sent_size, "400", "normal", INK)}
    {text_el(x2, sent_y, seg2, "Georgia", sent_size, "700", "normal", ORG_TXT)}
    {text_el(x3, sent_y, seg3, "Georgia", sent_size, "700", "normal", ORG_TXT)}
    {text_el(x4, sent_y, seg4, "Georgia", sent_size, "400", "normal", INK)}
  </g>

  <!-- Crisp deep editorial navy open-top bracket under "barbed" -->
  <g id="annotation-human-span">
    <line x1="{b_x0:.2f}" y1="63.5" x2="{b_x0:.2f}" y2="68.0" stroke="{BLU_BDR}" stroke-width="1.4" stroke-linecap="square"/>
    <line x1="{b_x0:.2f}" y1="68.0" x2="{b_x1:.2f}" y2="68.0" stroke="{BLU_BDR}" stroke-width="1.4" stroke-linecap="square"/>
    <line x1="{b_x1:.2f}" y1="63.5" x2="{b_x1:.2f}" y2="68.0" stroke="{BLU_BDR}" stroke-width="1.4" stroke-linecap="square"/>
    <line x1="{b_mid:.2f}" y1="68.0" x2="{b_mid:.2f}" y2="72.4" stroke="{BLU_BDR}" stroke-width="1.25"/>
    {text_centered(b_mid, 82.0, "human-marked lexical bias span", "Arial", 8.6, "700", "normal", BLU_TXT)}
  </g>

  <!-- Warm editorial branching connectors -->
  <g id="branch-arrows">
    <line x1="{div_x:.2f}" y1="86.5" x2="{div_x:.2f}" y2="93.0" stroke="{RULE}" stroke-width="1.3"/>
    <line x1="{col1_cx:.2f}" y1="93.0" x2="{col2_cx:.2f}" y2="93.0" stroke="{RULE}" stroke-width="1.3"/>
    <line x1="{col1_cx:.2f}" y1="93.0" x2="{col1_cx:.2f}" y2="100.5" stroke="{RULE}" stroke-width="1.3"/>
    <line x1="{col2_cx:.2f}" y1="93.0" x2="{col2_cx:.2f}" y2="100.5" stroke="{RULE}" stroke-width="1.3"/>
    {arrow_head_down(col1_cx, 104.5, size=4.0)}
    {arrow_head_down(col2_cx, 104.5, size=4.0)}
    <line x1="{div_x:.2f}" y1="107.0" x2="{div_x:.2f}" y2="243.0" stroke="{RULE}" stroke-width="1.0"/>
  </g>

  <!-- ================= LEFT COLUMN: Original wording ================= -->
  <g id="column-original">
    {text_centered(col1_cx, 112.5, "Original wording", "Arial", 10.3, "700", "normal", INK)}
    {text_centered(col1_cx, 124.5, "All 3 models key on “barbed response”", "Arial", 8.7, "400", "normal", MUTED)}

{left_bars_svg}

    {dashed_vline(c1_50, row_ys[0] - 3, last_bar_bot + 4.0)}
    {text_centered(c1_50, last_bar_bot + 13.5, "50% threshold", "Arial", 8.3, "400", "normal", MUTED)}
    {text_centered(col1_cx, 241.5, "All 3 correct (27 pp confidence spread)", "Arial", 9.1, "700", "normal", SUB)}
  </g>

  <!-- ================= RIGHT COLUMN: Same bias, 2-word paraphrase ================= -->
  <g id="column-paraphrase">
    {text_centered(col2_cx - 6.0, 112.5, hdr_r, "Arial", 10.3, "700", "normal", INK)}
    {draw_pencil_mark_flat(pencil_cx - 4.0, 109.5)}
    {text_el(sub_r_x1, sub_r_y, sub_r_1, "Arial", 8.7, "400", "normal", MUTED)}
    {draw_inline_arrow(arr_x, sub_r_y - 2.8, 9.5, MUTED)}
    {text_el(sub_r_x2, sub_r_y, sub_r_2, "Georgia", 8.8, "400", "italic", INK)}

{right_bars_svg}

    {dashed_vline(c2_50, row_ys[0] - 3, last_bar_bot + 4.0)}
    {text_centered(c2_50, last_bar_bot + 13.5, "50% threshold", "Arial", 8.3, "400", "normal", MUTED)}
    {text_centered(col2_cx, 241.5, "All 3 flip wrong (−42 to −58 pp)", "Arial", 9.1, "700", "normal", SUB)}
  </g>
</svg>
"""
    return svg


def main():
    svg = build_svg()
    assert "<tspan" not in svg, "Found <tspan>!"
    assert "text-anchor=" not in svg, "Found text-anchor!"
    assert "transform=" not in svg, "Found transform=!"

    with open(SVG_OUT, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"Wrote Figma-hardened unified SVG: {SVG_OUT}")

    doc = fitz.open(SVG_OUT)
    pdf_bytes = doc.convert_to_pdf()
    pdoc = fitz.open("pdf", pdf_bytes)
    pdoc.save(PDF_OUT, deflate=True)
    pdoc.save(TEX_PDF, deflate=True)
    print(f"Wrote vector PDFs: {PDF_OUT} and {TEX_PDF} ({W}x{H} pt)")

    pix = pdoc[0].get_pixmap(dpi=600, alpha=False)
    pix.save(PNG_OUT)
    print(f"Wrote 600 DPI PNG: {PNG_OUT} ({pix.width}x{pix.height} px)")


if __name__ == "__main__":
    main()
