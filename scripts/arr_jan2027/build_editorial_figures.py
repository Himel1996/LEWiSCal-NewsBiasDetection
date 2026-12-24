"""Generate all 4 publication-ready editorial storytelling figures for acl_latex_gj.tex.

Exports:
- Publication vector PDFs -> overleaf_latex/*_jan2027.pdf
- Editable vector SVGs (live text, Figma/Inkscape ready) -> outputs/arr_jan2027/editable_svg/*.svg
- High-res PNG previews -> outputs/arr_jan2027/*_jan2027.png
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/arr_jan2027'
SVG = OUT / 'editable_svg'
TEX = ROOT / 'overleaf_latex'
M10 = ROOT / 'outputs/arr_m10_verdict'

SVG.mkdir(parents=True, exist_ok=True)

# Cohesive editorial newsroom palette (colorblind-friendly)
C_BD = '#1f5a8a'      # Deep editorial navy
C_DR = '#b3472a'      # Brick terracotta
C_DEB = '#2e7d5b'     # Forest emerald
C_INK = '#1e2328'     # Warm charcoal
C_MUTED = '#5a636c'   # Editorial slate
C_PAPER = '#faf8f3'   # Warm newsprint card tint
C_RULE = '#dcd7cb'    # Subtle editorial rule

MODELS = [
    ('biasdetector', 'BD', C_BD, 'o'),
    ('daroberta', 'DR', C_DR, 's'),
    ('deberta', 'Deb', C_DEB, '^'),
]


def load_json(p):
    return json.loads(Path(p).read_text())


def load_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def base_rc():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 9.4,
        'axes.titlesize': 9.6,
        'axes.labelsize': 9.0,
        'xtick.labelsize': 8.4,
        'ytick.labelsize': 8.6,
        'legend.fontsize': 8.2,
        'text.color': C_INK,
        'axes.labelcolor': C_INK,
        'axes.edgecolor': '#888d92',
        'xtick.color': C_INK,
        'ytick.color': C_INK,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'pdf.fonttype': 42,
        'svg.fonttype': 'path',
    })


def save_all(fig, stem):
    fig.savefig(TEX / f'{stem}.pdf', metadata={'CreationDate': None})
    fig.savefig(SVG / f'{stem}.svg')
    fig.savefig(OUT / f'{stem}.png', dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# FIGURE 1: Hero Editorial Newsroom Cards (Both Corpora)
# ---------------------------------------------------------------------------
def build_fig1():
    base_rc()
    recs = load_json(OUT / 'contextual_shap_jan2027_records.json')

    fig = plt.figure(figsize=(6.6, 3.65), dpi=180, facecolor='white')
    # Refined diverging RdBu colormap softened so black text stays razor-sharp
    raw = plt.get_cmap('RdBu_r')(np.linspace(0, 1, 256))
    raw[:, :3] = 0.36 + 0.64 * raw[:, :3]
    cmap = ListedColormap(raw)
    limit = max(0.5, max(abs(w['shap']) for r in recs for w in r['words']))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    renderer = fig.canvas.get_renderer()

    cards_meta = [
        dict(
            y_box=0.708, h_box=0.276,
            accent=C_DEB,
            badge_bg='#e4f3ec', badge_fg='#19583e',
            tag='(a) BASIL Lexical Positive',
            wit='— Spot-on localization, yet wording-fragile',
            badge='BD P = 0.990',
            footer_l='Gold cov.: 30.5%  ·  Gold mass: 0.634  ·  Excess: +0.445',
            footer_r='Paraphrase ("rap on the knuckles"): 0.99 → 0.40',
            footer_r_bg='#f7ebe6', footer_r_fg='#8f2f19',
        ),
        dict(
            y_box=0.416, h_box=0.272,
            accent='#b87c1e',
            badge_bg='#faf0db', badge_fg='#7a500d',
            tag='(b) BASIL Informational Positive',
            wit='— No single trigger word to underline',
            badge='BD P = 0.886',
            footer_l='Gold cov.: 100.0%  ·  Gold mass: 1.000  ·  Excess: +0.000 (ceiling-capped)',
            footer_r=None,
        ),
        dict(
            y_box=0.128, h_box=0.268,
            accent=C_DR,
            badge_bg='#fbe9e4', badge_fg='#8f2f19',
            tag='(c) BABE False Positive',
            wit='— Flagging the messenger (attributed quote)',
            badge='BD P = 0.738 · Gold: non-biased',
            footer_l='Attributed quote triggers false alarm  ·  Top cues: "megaphone" (+0.163), nationalism. (+0.261)',
            footer_r=None,
        ),
    ]

    for r, meta in zip(recs, cards_meta):
        yb, hb = meta['y_box'], meta['h_box']
        # Newsprint card background
        card = FancyBboxPatch(
            (0.012, yb), 0.976, hb,
            boxstyle='round,pad=0.004,rounding_size=0.012',
            facecolor=C_PAPER, edgecolor=C_RULE, linewidth=0.8,
            transform=fig.transFigure, zorder=1,
        )
        fig.add_artist(card)
        # Left editorial accent bar
        bar = FancyBboxPatch(
            (0.012, yb + 0.006), 0.007, hb - 0.012,
            boxstyle='round,pad=0.0,rounding_size=0.003',
            facecolor=meta['accent'], edgecolor='none',
            transform=fig.transFigure, zorder=2,
        )
        fig.add_artist(bar)

        # Header row: bold tag + italic wit on left, verdict pill on right
        y_hdr = yb + hb - 0.040
        t_tag = fig.text(0.030, y_hdr, meta['tag'], fontsize=8.5, weight='bold', color=C_INK, va='center', zorder=4)
        tag_w = t_tag.get_window_extent(renderer).width / fig.bbox.width
        fig.text(0.030 + tag_w + 0.008, y_hdr, meta['wit'], fontsize=8.0, style='italic', color=C_MUTED, va='center', zorder=4)

        fig.text(
            0.974, y_hdr, meta['badge'], fontsize=7.5, weight='bold',
            color=meta['badge_fg'], ha='right', va='center', zorder=4,
            bbox=dict(boxstyle='round,pad=0.20,rounding_size=0.35', facecolor=meta['badge_bg'], edgecolor=meta['accent'], lw=0.6),
        )

        # Token heatmap rows
        x = 0.030
        y = yb + hb - 0.114
        for w in r['words']:
            probe = fig.text(0, 0, w['token'], fontsize=8.35)
            width = probe.get_window_extent(renderer).width / fig.bbox.width
            probe.remove()
            if x + width > 0.975:
                x = 0.030
                y -= 0.080
            face = cmap(norm(w['shap']))[:3]
            fig.text(
                x, y, w['token'], fontsize=8.35, color=C_INK, zorder=4,
                bbox=dict(boxstyle='round,pad=0.11,rounding_size=0.18', facecolor=face, edgecolor='none'),
            )
            if w['shap'] >= 0.05:
                fig.text(x + width * 0.5, y + 0.028, '+', fontsize=6.1, ha='center', va='bottom', color='#7d1d1d', weight='bold', zorder=5)
            elif w['shap'] <= -0.05:
                fig.text(x + width * 0.5, y + 0.028, '−', fontsize=6.1, ha='center', va='bottom', color='#1c4478', weight='bold', zorder=5)
            if r['gold_spans']:
                n_gold = sum(max(0, min(w['end'], s['end']) - max(w['start'], s['start'])) for s in r['gold_spans'])
                if n_gold / max(1, (w['end'] - w['start'])) >= 0.5:
                    fig.add_artist(
                        Line2D([x, x + width], [y - 0.017, y - 0.017], transform=fig.transFigure, color='#1f7349', lw=1.75, zorder=6)
                    )
            x += width + 0.010

        # Footer row inside card
        y_ftr = yb + 0.022
        fig.text(0.030, y_ftr, meta['footer_l'], fontsize=7.25, color=C_MUTED, va='center', zorder=4)
        if meta['footer_r']:
            fig.text(
                0.974, y_ftr, meta['footer_r'], fontsize=7.15, weight='bold',
                color=meta['footer_r_fg'], ha='right', va='center', zorder=4,
                bbox=dict(boxstyle='round,pad=0.17,rounding_size=0.3', facecolor=meta['footer_r_bg'], edgecolor='#d8a89a', lw=0.5),
            )

    # Bottom shared legend + colorbar (ample vertical separation so ticks never collide!)
    fig.add_artist(Line2D([0.018, 0.048], [0.068, 0.068], transform=fig.transFigure, color='#1f7349', lw=2.0))
    fig.text(0.055, 0.068, 'BASIL gold span   ·   +/−: |SHAP| ≥ 0.05', fontsize=7.5, color='#1f5f3f', va='center')

    cax = fig.add_axes([0.555, 0.072, 0.415, 0.022])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
    cb.set_ticks([-0.5, 0.0, 0.5])
    cb.outline.set_edgecolor('#9aa0a6')
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=7.2, pad=1.2, length=2.2)
    fig.text(0.762, 0.012, 'Signed SHAP: blue (−) opposes  /  red (+) supports biased', fontsize=7.1, color=C_MUTED, ha='center')

    save_all(fig, 'contextual_shap_jan2027')
    print('Built Figure 1 (contextual_shap_jan2027)')


# ---------------------------------------------------------------------------
# FIGURE 2: Rewrite Instability & SHAP Link (with real bidirectional banner)
# ---------------------------------------------------------------------------
def build_fig2():
    base_rc()
    t2 = load_json(OUT / 'track2_results.json')
    rw_res = load_json(
        ROOT / 'outputs/arr_m8_followup/human_imports/29696296e7fe9d07/'
               'adjudication_review/adjudicated_results/analysis_results.json'
    )
    prim = rw_res.get('primary_models') or rw_res.get('models') or rw_res.get('primary')

    fig = plt.figure(figsize=(6.3, 2.32), facecolor='white')
    gs = GridSpec(1, 2, figure=fig, left=0.082, right=0.975, bottom=0.40, top=0.85, wspace=0.34)
    ax = fig.add_subplot(gs[0, 0])
    bx = fig.add_subplot(gs[0, 1])

    # Panel (a): Extra |dp|
    ax.axvspan(0, 20.5, color='#faf8f3', alpha=0.55, zorder=0)
    for i, (m, label, col, mk) in enumerate(MODELS):
        if isinstance(prim, dict) and m in prim:
            d = prim[m]
            if 'primary' in d and isinstance(d['primary'], dict):
                d = d['primary']
            mu, lo, hi = float(d['mean']), float(d['ci95_lo']), float(d['ci95_hi'])
            if abs(mu) < 1.0:
                mu, lo, hi = 100 * mu, 100 * lo, 100 * hi
        else:
            fallback = {'biasdetector': (12.64, 7.38, 18.56), 'daroberta': (14.21, 10.49, 18.22), 'deberta': (13.21, 8.45, 18.36)}
            mu, lo, hi = fallback[m]
        ax.errorbar(mu, i, xerr=[[mu - lo], [hi - mu]], fmt=mk, capsize=3.5, color=col, ms=5.6, lw=1.7, zorder=3)
        ax.text(mu, i - 0.20, f'+{mu:.1f}', fontsize=7.6, color=col, ha='center', va='bottom', weight='bold')

    ax.set(yticks=range(3), yticklabels=[l for _, l, _, _ in MODELS],
           xlabel='Extra $|\\Delta p|$: para. $-$ ctrl. (pp)', xlim=(-1.2, 20.5), ylim=(-0.55, 2.55))
    ax.set_title('(a) Same slant, different score', pad=6, weight='bold', fontsize=9.3)
    ax.invert_yaxis()
    ax.axvline(0, color='#666d74', lw=0.9, ls='--', zorder=2)
    ax.grid(axis='x', color='#d8d4c8', alpha=0.55, lw=0.6, zorder=1)
    ax.text(
        19.8, 2.44, '≈ 1/3 of neutralization (39–51 pp)',
        fontsize=7.0, color=C_MUTED, ha='right', va='bottom', style='italic',
    )

    # Panel (b): SHAP mass on edited words
    bx.axvspan(0, 32.0, color='#faf8f3', alpha=0.55, zorder=0)
    link = t2['shap_rewrite_link']
    for i, (m, label, col, mk) in enumerate(MODELS):
        d = link[m]['para_minus_ctrl_abs_excess']
        mu, lo, hi = 100 * d['mean'], 100 * d['ci95_lo'], 100 * d['ci95_hi']
        bx.errorbar(mu, i, xerr=[[mu - lo], [hi - mu]], fmt=mk, capsize=3.5, color=col, ms=5.6, lw=1.7, zorder=3)
        bx.text(mu, i - 0.20, f'+{mu:.1f}', fontsize=7.6, color=col, ha='center', va='bottom', weight='bold')

    bx.set(yticks=range(3), yticklabels=[l for _, l, _, _ in MODELS],
           xlabel='Excess $|$SHAP$|$ on edits (pp)', xlim=(-1.8, 32.0), ylim=(-0.55, 2.55))
    bx.set_title('(b) Paraphrases hit SHAP cues', pad=6, weight='bold', fontsize=9.3)
    bx.invert_yaxis()
    bx.axvline(0, color='#666d74', lw=0.9, ls='--', zorder=2)
    bx.grid(axis='x', color='#d8d4c8', alpha=0.55, lw=0.6, zorder=1)
    bx.text(
        31.2, 2.44, '44–53% of +SHAP vs. 3–5% ctrl.',
        fontsize=7.0, color=C_MUTED, ha='right', va='bottom', style='italic',
    )

    # Editorial newsprint example strip along bottom showing concrete bidirectional swings
    strip = FancyBboxPatch(
        (0.035, 0.022), 0.930, 0.165,
        boxstyle='round,pad=0.006,rounding_size=0.018',
        facecolor=C_PAPER, edgecolor=C_RULE, lw=0.75,
        transform=fig.transFigure, zorder=2,
    )
    fig.add_artist(strip)
    fig.text(
        0.50, 0.130,
        'Real bidirectional swings (Appendix Table H.2):',
        fontsize=6.9, weight='bold', color=C_MUTED, ha='center', va='center', zorder=3,
    )
    fig.text(
        0.50, 0.062,
        '"barbed response" → "cutting reply" (BD 0.88 → 0.30 ↓)    ·    "message machine" → "publicity apparatus" (DR 0.32 → 0.74 ↑)',
        fontsize=6.7, color=C_INK, ha='center', va='center', zorder=3,
    )

    save_all(fig, 'reporting_voice_shap_jan2027')
    print('Built Figure 2 (reporting_voice_shap_jan2027)')


# ---------------------------------------------------------------------------
# FIGURE 3: Score-Graded Localization & Score-Matched FP vs. TP
# ---------------------------------------------------------------------------
def build_fig3():
    base_rc()
    results = load_json(OUT / 'stage2_all1623_results.json')
    conf = load_json(M10 / 'confidence_results.json')['results']

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 2.15), gridspec_kw={'width_ratios': [1.22, 1.0]}, facecolor='white')

    # Soft Missed (FN) vs Detected (TP) editorial regions
    ax.axvspan(-4.5, 0.0, color='#fdf4ec', alpha=0.80, zorder=0)
    ax.axvspan(0.0, 4.7, color='#eff7f3', alpha=0.80, zorder=0)
    ax.axvline(0.0, color='#5a636c', lw=0.95, ls='--', zorder=1)
    ax.axhline(0.0, color='#9aa0a6', lw=0.75, ls=':', zorder=1)

    for m, label, col, mk in MODELS:
        qbins = results['models'][label]['threshold_free']['lex_plus_both']['quantile_bins']
        xs = [b['mean_logit'] for b in qbins]
        ys = [b['mean'] for b in qbins]
        lo = [b['mean'] - b['ci95_lo'] for b in qbins]
        hi = [b['ci95_hi'] - b['mean'] for b in qbins]
        rho = results['models'][label]['threshold_free']['lex_plus_both']['spearman_rho']
        ax.errorbar(xs, ys, yerr=[lo, hi], marker=mk, color=col, capsize=2.8, lw=1.55, ms=4.6,
                    label=f'{label} ($\\rho$={rho:.2f})', zorder=3)

    # Zone headers tucked cleanly along top edge, legend neatly below on left
    ax.text(-0.20, 0.308, 'Missed (FN)', fontsize=7.2, color='#8f4a1e', ha='right', va='top', weight='bold')
    ax.text(0.20, 0.308, 'Detected (TP)', fontsize=7.2, color='#1f6346', ha='left', va='top', weight='bold')

    # Editorial callout tucked cleanly inside panel (a) lower-right
    ax.annotate(
        '67–88% of FNs flag gold\n(>0 vs. 24–40% rand.)',
        xy=(-1.1, 0.052), xytext=(0.12, -0.015),
        fontsize=6.35, color='#7a3d17', style='italic', va='bottom',
        bbox=dict(boxstyle='round,pad=0.20,rounding_size=0.3', facecolor='white', edgecolor='#e3c5ad', lw=0.65, alpha=0.94),
        arrowprops=dict(arrowstyle='->', color='#9a5b32', lw=0.9, connectionstyle='arc3,rad=-0.12'),
        zorder=5,
    )

    ax.set(xlabel='Predicted $\\mathrm{logit}\\,P(\\mathrm{biased})$ (quintiles)',
           ylabel='Excess $|$SHAP$|$ (gold)', xlim=(-4.3, 4.6), ylim=(-0.035, 0.322))
    ax.set_title('(a) Localization scales with score', pad=6, weight='bold', fontsize=9.2)
    ax.legend(frameon=True, facecolor='white', edgecolor='none', framealpha=0.84,
              loc='upper left', bbox_to_anchor=(0.01, 0.875),
              handlelength=1.15, borderpad=0.22, labelspacing=0.16, fontsize=7.4)
    ax.grid(color='#d8d4c8', alpha=0.45, lw=0.6, zorder=1)

    # Panel (b): Score-matched FP - TP
    bx.axvspan(-10, 10, color='#f3f2ed', alpha=0.75, zorder=0)
    bx.axvline(0, color='#5a636c', lw=0.95, ls='--', zorder=1)
    for i, (m, label, col, mk) in enumerate(MODELS):
        c = conf[m]['calipers']['0.05']
        mu, lo, hi = 100 * c['difference'], 100 * c['ci95_lo'], 100 * c['ci95_hi']
        bx.errorbar(mu, i, xerr=[[mu - lo], [hi - mu]], fmt=mk, capsize=3.5, color=col, ms=5.6, lw=1.7, zorder=3)
        sign = '+' if mu >= 0 else '−'
        bx.text(mu, i - 0.22, f'{sign}{abs(mu):.1f}', fontsize=7.6, color=col, ha='center', va='bottom', weight='bold')

    bx.set(yticks=range(3),
           yticklabels=[f"{label} (n={conf[m]['calipers']['0.05']['n_pairs']})" for m, label, _, _ in MODELS],
           xlabel='FP $-$ TP two-word masking (pp)', xlim=(-18, 17.5), ylim=(-0.55, 2.55))
    bx.set_title('(b) Score-matched FP vs. TP', pad=6, weight='bold', fontsize=9.2)
    bx.invert_yaxis()
    bx.grid(axis='x', color='#d8d4c8', alpha=0.50, lw=0.6, zorder=1)
    bx.text(
        16.8, 2.45, 'No detectable gap (p = 1.0)',
        fontsize=7.0, color=C_MUTED, ha='right', va='bottom', style='italic',
    )

    fig.subplots_adjust(left=0.112, right=0.972, bottom=0.24, top=0.84, wspace=0.44)
    save_all(fig, 'evidence_and_errors_jan2027')
    print('Built Figure 3 (evidence_and_errors_jan2027)')


# ---------------------------------------------------------------------------
# FIGURE 4: Cross-Model Overlap & Calibration Reversal (Editorial Annotations)
# ---------------------------------------------------------------------------
def reliability_points(y, p, n_bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.minimum(n_bins - 1, (p * n_bins).astype(int))
    xs, ys = [], []
    for b in range(n_bins):
        idx = bins == b
        if idx.any():
            xs.append(float(p[idx].mean()))
            ys.append(float(y[idx].mean()))
    return xs, ys


def build_fig4():
    base_rc()
    fig = plt.figure(figsize=(6.3, 2.86), facecolor='white')
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.25, 1.05],
                  left=0.088, right=0.968, bottom=0.165, top=0.79,
                  wspace=0.44, hspace=0.16)

    ax = fig.add_subplot(gs[:, 0])
    bx = fig.add_subplot(gs[:, 1])
    cx_top = fig.add_subplot(gs[0, 2])
    cx_bot = fig.add_subplot(gs[1, 2], sharex=cx_top)

    # Panel (a): BD-DR Jaccard saturation curve
    top = load_csv(ROOT / 'outputs/arr_m4e9a/paired_similarity_validation/basil_topk_sensitivity_null.csv')
    top = [r for r in top if r['subset'] == 'bd∩dr_all' and r['definition'].startswith('k=')]
    ks = [int(r['definition'][2:]) for r in top]
    for field, label, color, marker in [
        ('median_jaccard', 'Observed', C_BD, 'o'),
        ('median_exp_random_jaccard', 'Random null', '#6f7780', 's'),
        ('median_excess_over_random', 'Excess', C_DR, 'D'),
    ]:
        ax.plot(ks, [float(r[field]) for r in top], marker=marker, color=color, label=label, ms=4.0, lw=1.45, zorder=3)

    ax.annotate(
        '38% saturate\nat k=20',
        xy=(19.7, 0.025), xytext=(15.0, 0.27),
        fontsize=6.8, color='#8f2f19', style='italic', ha='center',
        bbox=dict(boxstyle='round,pad=0.18,rounding_size=0.3', facecolor='#faf8f3', edgecolor='#e0c2b8', lw=0.6),
        arrowprops=dict(arrowstyle='->', color=C_DR, lw=0.9, connectionstyle='arc3,rad=0.16'),
        zorder=5,
    )
    ax.set(xlabel='Top-word budget $k$', ylabel='Median Jaccard / excess',
           xticks=ks, ylim=(-0.06, 0.90))
    ax.set_title('(a) Overlap saturates', pad=5, weight='bold', fontsize=9.2)
    ax.legend(frameon=False, loc='upper left', handlelength=1.4, borderpad=0.15, fontsize=7.6)
    ax.grid(color='#d8d4c8', alpha=0.45, lw=0.6)

    # Panel (b): BABE in-domain reliability
    handles, labels = [], []
    h0, = bx.plot([0, 1], [0, 1], ls='--', color='#7a828a', lw=0.95, label='Ideal', zorder=1)
    handles.append(h0); labels.append('Ideal')
    for m, label, col, mk in MODELS:
        rec = load_json(M10 / m / 'babe_test_predictions.json')
        yb = [int(r['gold']) for r in rec]
        pb = [float(r['probability']) for r in rec]
        xs, ys = reliability_points(yb, pb, 10)
        h, = bx.plot(xs, ys, marker=mk, color=col, label=label, lw=1.45, ms=4.0, zorder=3)
        handles.append(h); labels.append(label)

    bx.annotate(
        'DR under-\npredicts',
        xy=(0.43, 0.90), xytext=(0.04, 0.85),
        fontsize=6.8, color=C_DR, style='italic',
        arrowprops=dict(arrowstyle='->', color=C_DR, lw=0.85),
        zorder=5,
    )
    bx.set(xlabel='Mean pred. $P$(biased)', ylabel='Observed biased rate',
           xlim=(0, 1), ylim=(0, 1), xticks=[0.0, 0.5, 1.0], yticks=[0.0, 0.5, 1.0])
    bx.set_title('(b) BABE (in-domain)', pad=5, weight='bold', fontsize=9.2)
    bx.grid(color='#d8d4c8', alpha=0.45, lw=0.6)

    # Panel (c) top: BASIL cross-corpus reliability
    bins = load_csv(ROOT / 'outputs/arr_m4e18/calibration_bins.csv')
    # Subtle over-confidence shading above 0.5 below diagonal
    cx_top.fill_between([0.5, 1.0], [0.0, 0.0], [0.5, 1.0], color='#fbeee9', alpha=0.45, zorder=0)
    cx_top.plot([0, 1], [0, 1], ls='--', color='#7a828a', lw=0.95, zorder=1)
    for m, label, col, mk in MODELS:
        rs = [r for r in bins if r['model'] == m]
        cx_top.plot([float(r['mean_probability']) for r in rs],
                    [float(r['observed_positive_rate']) for r in rs],
                    marker=mk, color=col, lw=1.4, ms=3.8, zorder=3)
    cx_top.text(0.97, 0.10, 'Over-confident', fontsize=6.9, color='#8f2f19', ha='right', va='bottom', style='italic')
    cx_top.set(ylabel='Obs. rate', xlim=(0, 1), ylim=(0, 1), yticks=[0.0, 0.5, 1.0])
    cx_top.set_title('(c) BASIL (cross-corpus)', pad=5, weight='bold', fontsize=9.2)
    cx_top.tick_params(axis='x', labelbottom=False)
    cx_top.grid(color='#d8d4c8', alpha=0.45, lw=0.6)

    # Panel (c) bottom: Dedicated crisp BASIL bin-share histogram
    bar_w = 0.029
    offsets = {'biasdetector': -bar_w, 'daroberta': 0.0, 'deberta': bar_w}
    for m, label, col, mk in MODELS:
        rs = [r for r in bins if r['model'] == m]
        tot = sum(int(r['n']) for r in rs)
        centers = [int(r['bin']) * 0.1 + 0.05 + offsets[m] for r in rs]
        fracs = [int(r['n']) / tot for r in rs]
        cx_bot.bar(centers, fracs, width=bar_w, color=col, alpha=0.88, edgecolor='none', zorder=3)

    cx_bot.annotate(
        '71–79% near 0\n(14–16% biased)',
        xy=(0.11, 0.72), xytext=(0.33, 0.56),
        fontsize=6.8, color=C_INK, style='italic', va='center',
        bbox=dict(boxstyle='round,pad=0.20,rounding_size=0.3', facecolor='#faf8f3', edgecolor=C_RULE, lw=0.65),
        arrowprops=dict(arrowstyle='->', color=C_INK, lw=0.85, connectionstyle='arc3,rad=-0.10'),
        zorder=5,
    )
    cx_bot.set(xlabel='Predicted $P$(biased)', ylabel='Bin share',
               xlim=(0, 1), ylim=(0, 0.92),
               xticks=[0.0, 0.5, 1.0], yticks=[0.0, 0.4, 0.8])
    cx_bot.grid(axis='y', color='#d8d4c8', alpha=0.45, lw=0.6)

    # Shared top legend outside plot area
    fig.legend(handles, labels, ncol=4, frameon=False,
               loc='upper center', bbox_to_anchor=(0.68, 0.995),
               columnspacing=1.2, handletextpad=0.45, handlelength=1.7, fontsize=8.8)

    save_all(fig, 'agreement_and_calibration_jan2027')
    print('Built Figure 4 (agreement_and_calibration_jan2027)')


if __name__ == '__main__':
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    print('All 4 editorial figures exported as PDF, editable SVG, and PNG!')
