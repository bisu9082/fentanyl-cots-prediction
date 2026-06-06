"""
COTS Toxicology Paper — Figure Generator (v3)
Author: Ku Kang / 2026-05-20
실행: cots_toxicology/ 루트에서 → python3 code/gen_figures_cots.py
의존성: pip install matplotlib numpy pandas scipy adjustText
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
import os, warnings
warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE       = os.path.dirname(SCRIPT_DIR)
FIG_OUT    = os.path.join(BASE, 'figures')
os.makedirs(FIG_OUT, exist_ok=True)

# ── Global style ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':      'DejaVu Sans',
    'axes.spines.top':  False,
    'axes.spines.right':False,
    'axes.linewidth':   1.3,
    'xtick.major.width':1.3,
    'ytick.major.width':1.3,
    'xtick.direction':  'out',
    'ytick.direction':  'out',
})

FS_PANEL  = 32
FS_LABEL  = 20
FS_TICK   = 18
FS_LEGEND = 16
FS_BAR    = 14
FS_ANNOT  = 12
PANEL_Y   = 1.18
DPI       = 200

# ── Colors ────────────────────────────────────────────────────────────────────
C_HIGH, C_MED, C_LOW   = '#C94F4A', '#E8943A', '#5B8DB8'
C_TEAL, C_PURPLE       = '#4AACB0', '#8E6BBF'
# Darker text versions (readable on white)
CT_HIGH, CT_MED, CT_LOW = '#8B1515', '#8B5200', '#1E4D7A'

TIER_HIGH_TH, TIER_MED_TH = 0.55, 0.40

def tier_color(v):
    return C_HIGH if v >= TIER_HIGH_TH else (C_MED if v >= TIER_MED_TH else C_LOW)

def tier_color_dark(v):
    return CT_HIGH if v >= TIER_HIGH_TH else (CT_MED if v >= TIER_MED_TH else CT_LOW)

# ── Load data ─────────────────────────────────────────────────────────────────
cots_df = pd.read_csv(os.path.join(BASE, 'data/cots_pilot.csv'))
nps_df  = pd.read_csv(os.path.join(BASE, 'results/nps_predictions.csv'))
cv_df   = pd.read_csv(os.path.join(BASE, 'results/cv_summary.csv'))
shap_m1 = pd.read_csv(os.path.join(BASE, 'results/shap_top20_Ki-only.csv'))
shap_m2 = pd.read_csv(os.path.join(BASE, 'results/shap_top20_COTS.csv'))

AD_INSIDE = {
    '4-Fluorofentanyl','Butyrfentanyl','Valerylfentanyl','Acetylfentanyl',
    'Methoxyacetylfentanyl','Cyclopropylfentanyl','3-Methylfentanyl',
    'Acrylfentanyl','Furanylfentanyl','beta-Hydroxyfentanyl',
    'alpha-Methylfentanyl','Ocfentanil','Lofentanil','Sufentanil',
}
nps_df['AD'] = nps_df['name'].apply(lambda x: 'Inside' if x in AD_INSIDE else 'Outside')

def parse_ms(s):
    a, b = s.split('±'); return float(a), float(b)
cv_df[['R2_mean','R2_sd']]     = cv_df['R2'].apply(lambda x: pd.Series(parse_ms(x)))
cv_df[['RMSE_mean','RMSE_sd']] = cv_df['RMSE'].apply(lambda x: pd.Series(parse_ms(x)))

pat_low  = mpatches.Patch(color=C_LOW,  alpha=0.88, label=f'Low (<{TIER_MED_TH})')
pat_med  = mpatches.Patch(color=C_MED,  alpha=0.88, label='Med (0.40–0.55)')
pat_high = mpatches.Patch(color=C_HIGH, alpha=0.88, label=f'High (≥{TIER_HIGH_TH})')

print(f"Loaded: cots={len(cots_df)}, nps={len(nps_df)}")


# ─────────────────────────────────────────────────────────────────────────────
# Label placement: bbox collision detection (Fig3B)
# ─────────────────────────────────────────────────────────────────────────────
def place_labels_no_overlap(ax, fig, xs, ys, labels, colors, fontsize,
                            forced=None):
    """
    Greedy label placement — left or right end of text adjacent to mark.
    Priority: right, left, upper-right, upper-left, lower-right, lower-left
    No overlap with other labels or markers.

    forced : dict  {original_label: (display_label, dx_c, dy_c, ha, va)}
             forces specific position/text for named compounds, skipping collision check.
    """
    renderer = fig.canvas.get_renderer()
    inv      = ax.transData.inverted()
    forced   = forced or {}

    DX = 0.028    # horizontal offset — halved from previous 0.055
    DY = 0.065    # vertical shift — halved from previous 0.13

    positions = [
        ( DX,  0,    'left',  'center'),   # right
        (-DX,  0,    'right', 'center'),   # left
        ( DX,  DY,   'left',  'bottom'),   # upper-right
        (-DX,  DY,   'right', 'bottom'),   # upper-left
        ( DX, -DY,   'left',  'top'),      # lower-right
        (-DX, -DY,   'right', 'top'),      # lower-left
    ]

    placed_boxes = []
    result_texts = []

    for xi, yi, lbl, col in zip(xs, ys, labels, colors):
        fig.canvas.draw()
        chosen = None

        # ── Forced placement override ──────────────────────────────────────
        if lbl in forced:
            disp_lbl, dx_c, dy_c, ha, va = forced[lbl]
            tx, ty = xi + dx_c, yi + dy_c
            tmp = ax.text(tx, ty, disp_lbl, fontsize=fontsize,
                          ha=ha, va=va, alpha=0)
            fig.canvas.draw()
            bb   = tmp.get_window_extent(renderer=renderer)
            bb_d = bb.transformed(inv)
            tmp.remove()
            PAD = 0.04
            bx0, by0 = bb_d.x0-PAD, bb_d.y0-PAD
            bx1, by1 = bb_d.x1+PAD, bb_d.y1+PAD
            chosen = ax.text(tx, ty, disp_lbl, fontsize=fontsize, color=col,
                             ha=ha, va=va, alpha=0.93)
            placed_boxes.append((bx0, by0, bx1, by1))
            result_texts.append(chosen)
            continue   # skip auto-placement for this label

        # ── Auto placement ─────────────────────────────────────────────────
        for dx_c, dy_c, ha, va in positions:
            tx, ty = xi + dx_c, yi + dy_c

            tmp = ax.text(tx, ty, lbl, fontsize=fontsize,
                          ha=ha, va=va, alpha=0)
            fig.canvas.draw()
            bb   = tmp.get_window_extent(renderer=renderer)
            bb_d = bb.transformed(inv)
            tmp.remove()

            PAD = 0.04
            bx0, by0 = bb_d.x0-PAD, bb_d.y0-PAD
            bx1, by1 = bb_d.x1+PAD, bb_d.y1+PAD

            MR = 0.028
            pt_hit = any(
                bx0 < px+MR and bx1 > px-MR and
                by0 < py+MR and by1 > py-MR
                for px, py in zip(xs, ys)
            )
            if pt_hit:
                continue

            lbl_hit = any(
                not (bx1 < ox0 or bx0 > ox1 or by1 < oy0 or by0 > oy1)
                for ox0, oy0, ox1, oy1 in placed_boxes
            )
            if lbl_hit:
                continue

            chosen = ax.text(tx, ty, lbl, fontsize=fontsize, color=col,
                             ha=ha, va=va, alpha=0.93)
            placed_boxes.append((bx0, by0, bx1, by1))
            result_texts.append(chosen)
            break

        if chosen is None:
            t = ax.text(xi+DX, yi, lbl, fontsize=fontsize, color=col,
                        ha='left', va='center', alpha=0.93)
            result_texts.append(t)

    return result_texts


# ══════════════════════════════════════════════════════════════════════════════
# FIG 1
# ══════════════════════════════════════════════════════════════════════════════
print("\n=== Fig1 ===")
fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(22, 10))
fig1.subplots_adjust(wspace=0.40)

# Panel A — COTS histogram
cots_vals  = cots_df['COTS'].values
mean_c, sd_c = cots_vals.mean(), cots_vals.std()
bins = np.linspace(0, 1, 26)
counts, edges = np.histogram(cots_vals, bins=bins)

for cnt, left, right in zip(counts, edges[:-1], edges[1:]):
    ax1a.bar(left, cnt, width=(right-left)*0.92, align='edge',
             color=tier_color((left+right)/2),
             edgecolor='white', lw=0.6, alpha=0.88)

for th, ls in [(TIER_MED_TH,'--'), (TIER_HIGH_TH,':')]:
    ax1a.axvline(th, color='#444444', lw=1.4, linestyle=ls, alpha=0.7)
ax1a.axvline(mean_c, color='#111111', lw=2.0, alpha=0.9)

# Legend — upper left
leg1a = ax1a.legend(handles=[pat_low, pat_med, pat_high], fontsize=FS_LEGEND,
                    loc='upper left', framealpha=0.88, edgecolor='#cccccc')
ax1a.add_artist(leg1a)

# Mean/SD box — upper left, below legend
# Use transAxes to position it just under the legend
ax1a.text(0.03, 0.74,
          f'Mean = {mean_c:.3f}\nSD    = {sd_c:.3f}',
          transform=ax1a.transAxes,
          fontsize=FS_BAR + 1, va='top', ha='left', color='#111111',
          bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                    edgecolor='#cccccc', alpha=0.90))

ax1a.set_xlabel('COTS', fontsize=FS_LABEL, labelpad=6)
ax1a.set_ylabel('Count', fontsize=FS_LABEL, labelpad=6)
ax1a.tick_params(labelsize=FS_TICK)
ax1a.set_xlim(0, 1)
ax1a.text(-0.08, PANEL_Y, 'A', transform=ax1a.transAxes,
          fontsize=FS_PANEL, fontweight='bold', va='top', ha='left')

# Panel B — NPS horizontal bars
nps_s = nps_df.sort_values('pred_COTS', ascending=True).reset_index(drop=True)
y_pos = np.arange(len(nps_s))

bars = ax1b.barh(y_pos, nps_s['pred_COTS'], height=0.72,
                 color=[tier_color(v) for v in nps_s['pred_COTS']],
                 edgecolor='white', lw=0.6, alpha=0.88)
for bar, (_, row) in zip(bars, nps_s.iterrows()):
    if row['AD'] == 'Outside':
        bar.set_hatch('////')
        bar.set_edgecolor('#555555')
        bar.set_linewidth(0.5)

for yi, val in zip(y_pos, nps_s['pred_COTS']):
    ax1b.text(val + 0.012, yi, f'{val:.3f}',
              va='center', ha='left', fontsize=FS_BAR, color='#222222')

for th, ls in [(TIER_MED_TH,'--'), (TIER_HIGH_TH,':')]:
    ax1b.axvline(th, color='#444444', lw=1.4, linestyle=ls, alpha=0.7)

ax1b.set_yticks(y_pos)
ax1b.set_yticklabels(nps_s['name'], fontsize=FS_BAR + 1)
ax1b.set_xlabel('Predicted COTS', fontsize=FS_LABEL, labelpad=6)
ax1b.tick_params(axis='x', labelsize=FS_TICK)
ax1b.set_xlim(0, 1.06)

pat_in  = mpatches.Patch(facecolor='#aaaaaa', edgecolor='#555555',
                          hatch='',    label='Inside AD')
pat_out = mpatches.Patch(facecolor='#aaaaaa', edgecolor='#555555',
                          hatch='////', label='Outside AD')
ax1b.legend(handles=[pat_low, pat_med, pat_high, pat_in, pat_out],
            fontsize=FS_LEGEND, loc='lower right',
            framealpha=0.88, edgecolor='#cccccc')
ax1b.text(-0.16, PANEL_Y, 'B', transform=ax1b.transAxes,
          fontsize=FS_PANEL, fontweight='bold', va='top', ha='left')

fig1.savefig(os.path.join(FIG_OUT, 'fig1_cots_nps.png'),
             dpi=DPI, bbox_inches='tight', facecolor='white')
plt.close(fig1)
print("Fig1 saved.")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 2
# ══════════════════════════════════════════════════════════════════════════════
print("=== Fig2 ===")
ALG_ORDER  = ['RandomForest','Ridge','XGBoost']
ALG_LABELS = ['RF','Ridge','XGBoost']
ALG_COLORS = [C_LOW, C_TEAL, C_HIGH]
models     = ['Ki-only','COTS']
bar_w      = 0.26
group_gap  = 1.0

fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(22, 9))
fig2.subplots_adjust(wspace=0.38)

def plot_grouped_bars(ax, metric, ylabel, ylim):
    x_centers = np.array([0.0, group_gap + len(ALG_ORDER)*bar_w])
    offsets   = np.linspace(-(len(ALG_ORDER)-1)/2*bar_w,
                             (len(ALG_ORDER)-1)/2*bar_w, len(ALG_ORDER))
    for alg, col, lbl, off in zip(ALG_ORDER, ALG_COLORS, ALG_LABELS, offsets):
        ms, sds = [], []
        for m in models:
            r = cv_df[(cv_df['Model']==m)&(cv_df['Algorithm']==alg)]
            ms.append(r[f'{metric}_mean'].values[0])
            sds.append(r[f'{metric}_sd'].values[0])
        x = x_centers + off
        ax.bar(x, ms, width=bar_w*0.9, color=col, alpha=0.88,
               edgecolor='white', lw=0.6, label=lbl,
               yerr=sds, capsize=5,
               error_kw={'elinewidth':1.5,'ecolor':'#333333','capthick':1.5})
        span = ylim[1]-ylim[0]
        for xi, mv, sv in zip(x, ms, sds):
            ax.text(xi, mv+sv+span*0.018, f'{mv:.3f}',
                    ha='center', va='bottom', fontsize=FS_BAR+1, color='#222222')
    ax.set_xticks(x_centers)
    ax.set_xticklabels(['M1 (pKᵢ)','M2 (COTS)'], fontsize=FS_LABEL)
    ax.set_ylabel(ylabel, fontsize=FS_LABEL, labelpad=6)
    ax.tick_params(labelsize=FS_TICK)
    ax.set_ylim(*ylim)
    ax.legend(fontsize=FS_LEGEND, loc='upper right',
              framealpha=0.88, edgecolor='#cccccc')

plot_grouped_bars(ax2a, 'R2',   'Cross-validated R²',   (0.0, 1.0))
ax2a.axhline(1.0, color='#cccccc', lw=0.8, linestyle='--')
ax2a.text(-0.08, PANEL_Y, 'A', transform=ax2a.transAxes,
          fontsize=FS_PANEL, fontweight='bold', va='top', ha='left')

plot_grouped_bars(ax2b, 'RMSE', 'Cross-validated RMSE', (0.0, 1.1))
ax2b.text(-0.08, PANEL_Y, 'B', transform=ax2b.transAxes,
          fontsize=FS_PANEL, fontweight='bold', va='top', ha='left')

fig2.savefig(os.path.join(FIG_OUT, 'fig2_cv_performance.png'),
             dpi=DPI, bbox_inches='tight', facecolor='white')
plt.close(fig2)
print("Fig2 saved.")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 3
# ══════════════════════════════════════════════════════════════════════════════
print("=== Fig3 ===")
fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(22, 10))
fig3.subplots_adjust(wspace=0.44)

# ── Panel A: pKi vs COTS (n=508) ─────────────────────────────────────────────
pki_v = cots_df['pKi'].values
cots_v = cots_df['COTS'].values
rho_a, _ = stats.spearmanr(pki_v, cots_v)

ax3a.scatter(pki_v, cots_v,
             c=[tier_color(c) for c in cots_v],
             alpha=0.38, s=20, linewidths=0, rasterized=True)

sl, ic = stats.linregress(pki_v, cots_v)[:2]
xr = np.linspace(pki_v.min(), pki_v.max(), 200)
ax3a.plot(xr, sl*xr+ic, color='#111111', lw=1.8, alpha=0.85)

for th, ls in [(TIER_MED_TH,'--'), (TIER_HIGH_TH,':')]:
    ax3a.axhline(th, color='#666666', lw=1.2, linestyle=ls, alpha=0.55)

# Legend — upper left
ax3a.legend(handles=[pat_low, pat_med, pat_high], fontsize=FS_LEGEND,
            loc='upper left', framealpha=0.88, edgecolor='#cccccc')

# Stats box — lower RIGHT
ax3a.text(0.97, 0.04,
          f'Spearman ρ = {rho_a:.3f}\nn = {len(pki_v)}',
          transform=ax3a.transAxes, fontsize=FS_LEGEND,
          va='bottom', ha='right',
          bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                    edgecolor='#cccccc', alpha=0.92))

ax3a.set_xlabel('pKᵢ',  fontsize=FS_LABEL, labelpad=6)
ax3a.set_ylabel('COTS', fontsize=FS_LABEL, labelpad=6)
ax3a.tick_params(labelsize=FS_TICK)
ax3a.set_ylim(-0.05, 1.05)
ax3a.text(-0.10, PANEL_Y, 'A', transform=ax3a.transAxes,
          fontsize=FS_PANEL, fontweight='bold', va='top', ha='left')

# ── Panel B: External NPS validation (n=17) ───────────────────────────────────
nps_ext = nps_df[(nps_df['in_train']==False) & nps_df['Ki_nM_lit'].notna()].copy()
nps_ext['lit_pKi'] = -np.log10(nps_ext['Ki_nM_lit'] * 1e-9)
rho_b, _ = stats.spearmanr(nps_ext['lit_pKi'], nps_ext['pred_pKi'])
print(f"  Fig3B n={len(nps_ext)}, ρ={rho_b:.4f}")

# Scatter — tier color per point
ax3b.scatter(nps_ext['lit_pKi'], nps_ext['pred_pKi'],
             c=[tier_color(v) for v in nps_ext['pred_COTS']],
             s=75, alpha=0.92, linewidths=0.8, edgecolors='white', zorder=3)

# NO guide lines (removed per user instruction)

# Legend — upper LEFT
ax3b.legend(handles=[pat_low, pat_med, pat_high], fontsize=FS_LEGEND,
            loc='upper left', framealpha=0.88, edgecolor='#cccccc')

# Stats box — upper RIGHT
ax3b.text(0.97, 0.97,
          f'Spearman ρ = {rho_b:.3f}\nn = {len(nps_ext)}',
          transform=ax3b.transAxes, fontsize=FS_LEGEND,
          va='top', ha='right',
          bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                    edgecolor='#cccccc', alpha=0.92))

ax3b.set_xlabel('Literature pKᵢ',  fontsize=FS_LABEL, labelpad=6)
ax3b.set_ylabel('Predicted pKᵢ',   fontsize=FS_LABEL, labelpad=6)
ax3b.tick_params(labelsize=FS_TICK)

xlim_b = [nps_ext['lit_pKi'].min()-0.4, nps_ext['lit_pKi'].max()+0.55]
ylim_b = [nps_ext['pred_pKi'].min()-0.5, nps_ext['pred_pKi'].max()+0.55]
ax3b.set_xlim(xlim_b)
ax3b.set_ylim(ylim_b)

ax3b.text(-0.12, PANEL_Y, 'B', transform=ax3b.transAxes,
          fontsize=FS_PANEL, fontweight='bold', va='top', ha='left')

# Forced overrides — two-line label + fixed position for Butyrfentanyl
# (lit_pKi=8.081 is near left axis edge; left placement goes off-canvas)
# Format: {orig_label: (display_label, dx, dy, ha, va)}
# dx=0.028 (=DX), dy=±0.065 (=DY) — 모든 오프셋 동일 간격
_LR = dict(dx= 0.028, dy=-0.065, ha='left', va='top')     # lower-right
_UR = dict(dx= 0.028, dy= 0.065, ha='left', va='bottom')  # upper-right
_R  = dict(dx= 0.028, dy= 0.000, ha='left', va='center')  # right

def _f(lbl, d): return (lbl, d['dx'], d['dy'], d['ha'], d['va'])

FORCED_LABELS = {
    'Butyrfentanyl':        _f('Butyr-\nfentanyl', _LR),
    'Etazene':              _f('Etazene',           _LR),
    'beta-Hydroxyfentanyl': _f('beta-Hydroxy\nfentanyl', _UR),
    'Acetylfentanyl':       _f('Acetylfentanyl',    _UR),   # UR
    'Acrylfentanyl':        _f('Acrylfentanyl',     _UR),   # UR
    'Furanylfentanyl':      _f('Furanylfentanyl',   _LR),
    'Metonitazene':         _f('Metonitazene',      _R),    # R
    'Butonitazene':         _f('Butonitazene',      _R),    # R
    'Protonitazene':        _f('Protonitazene',     _UR),
}

# Collision-free labels — darker tier color, adjacent to marker
fig3.canvas.draw()
place_labels_no_overlap(
    ax3b, fig3,
    xs=nps_ext['lit_pKi'].values,
    ys=nps_ext['pred_pKi'].values,
    labels=nps_ext['name'].tolist(),
    colors=[tier_color_dark(v) for v in nps_ext['pred_COTS'].values],
    fontsize=FS_ANNOT,
    forced=FORCED_LABELS,
)

fig3.savefig(os.path.join(FIG_OUT, 'fig3_scatter.png'),
             dpi=DPI, bbox_inches='tight', facecolor='white')
plt.close(fig3)
print("Fig3 saved.")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 4
# ══════════════════════════════════════════════════════════════════════════════
print("=== Fig4 ===")
TOP_N = 15

def feat_type(n):
    return 'Fingerprint' if n.lower().startswith('fp_') else 'Descriptor'

shap1_15 = shap_m1.head(TOP_N).copy()
shap2_15 = shap_m2.head(TOP_N).copy()
shap1_15['Type'] = shap1_15['Feature'].apply(feat_type)
shap2_15['Type'] = shap2_15['Feature'].apply(feat_type)

fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(22, 10))
fig4.subplots_adjust(wspace=0.60)

def plot_shap(ax, df, title, c_desc, c_fp, panel_label, leg_anchor=None):
    df_p  = df.sort_values('MeanAbsSHAP', ascending=True).reset_index(drop=True)
    cols  = [c_fp if t=='Fingerprint' else c_desc for t in df_p['Type']]
    y_pos = np.arange(len(df_p))
    ax.barh(y_pos, df_p['MeanAbsSHAP'], height=0.72,
            color=cols, edgecolor='white', lw=0.6, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_p['Feature'], fontsize=FS_BAR + 2)
    ax.set_xlabel('Mean |SHAP value|', fontsize=FS_LABEL, labelpad=6)
    ax.tick_params(axis='x', labelsize=FS_TICK)
    ax.set_title(title, fontsize=FS_LABEL+2, pad=10, fontweight='bold')
    x_max = df_p['MeanAbsSHAP'].max()
    for yi, val in zip(y_pos, df_p['MeanAbsSHAP']):
        ax.text(val + x_max*0.012, yi, f'{val:.4f}',
                va='center', ha='left', fontsize=FS_BAR, color='#333333')
    pat_d = mpatches.Patch(color=c_desc, alpha=0.88, label='Descriptor')
    pat_f = mpatches.Patch(color=c_fp,   alpha=0.88, label='Fingerprint')
    if leg_anchor:
        ax.legend(handles=[pat_d, pat_f], fontsize=FS_LEGEND,
                  loc='lower right', framealpha=0.88, edgecolor='#cccccc',
                  bbox_to_anchor=leg_anchor)
    else:
        ax.legend(handles=[pat_d, pat_f], fontsize=FS_LEGEND,
                  loc='lower right', framealpha=0.88, edgecolor='#cccccc')
    ax.text(-0.22, PANEL_Y, panel_label, transform=ax.transAxes,
            fontsize=FS_PANEL, fontweight='bold', va='top', ha='left')

plot_shap(ax4a, shap1_15, 'M1 (pKᵢ — XGBoost)',
          c_desc=C_MED, c_fp=C_HIGH, panel_label='A')

# Fig4B: legend pushed more right, x-ticks rotated
plot_shap(ax4b, shap2_15, 'M2 (COTS — Ridge)',
          c_desc=C_TEAL, c_fp=C_PURPLE, panel_label='B',
          leg_anchor=(1.02, 0.0))   # anchor outside right edge

ax4b.set_xlim(0, 0.0205)
ax4b.xaxis.set_major_locator(plt.MultipleLocator(0.005))
ax4b.tick_params(axis='x', labelsize=FS_TICK, rotation=30)
for lbl in ax4b.get_xticklabels():
    lbl.set_ha('right')

fig4.savefig(os.path.join(FIG_OUT, 'fig4_shap.png'),
             dpi=DPI, bbox_inches='tight', facecolor='white')
plt.close(fig4)
print("Fig4 saved.")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n=== Done ===")
for fn in ['fig1_cots_nps.png','fig2_cv_performance.png',
           'fig3_scatter.png','fig4_shap.png']:
    p = os.path.join(FIG_OUT, fn)
    print(f"  {fn}: {os.path.getsize(p)//1024} KB")
