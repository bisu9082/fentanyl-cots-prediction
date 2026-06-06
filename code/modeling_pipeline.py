"""
modeling_pipeline.py
─────────────────────────────────────────────────────────────────
Two-Model Strategy for Opioid Toxicity Prediction
─────────────────────────────────────────────────────────────────
Model 1 : Ki-only (pKi, n~3,700) — large-scale coverage
Model 2 : COTS    (Ki+EC50, n~559) — mechanistic composite

Run: python3 modeling_pipeline.py
─────────────────────────────────────────────────────────────────
"""

import os, warnings, sys
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import KFold, cross_validate
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
from rdkit.ML.Descriptors import MoleculeDescriptors
warnings.filterwarnings('ignore')

# ── Optionally use XGBoost ────────────────────────────────────
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
    print("[INFO] XGBoost available")
except ImportError:
    HAS_XGB = False
    print("[INFO] XGBoost not found — using GradientBoosting instead")

try:
    import shap
    HAS_SHAP = True
    print("[INFO] SHAP available")
except ImportError:
    HAS_SHAP = False
    print("[INFO] SHAP not found — skipping SHAP analysis")

# ── Paths ──────────────────────────────────────────────────────
BASE  = os.path.dirname(os.path.abspath(__file__))
DATA  = os.path.join(BASE, "../data")
FIG   = os.path.join(BASE, "../figures")
RES   = os.path.join(BASE, "../results")
for d in [FIG, RES]: os.makedirs(d, exist_ok=True)


# ══════════════════════════════════════════════════════════════
# 1. Feature Computation
# ══════════════════════════════════════════════════════════════
RDKIT_DESCS = [x[0] for x in Descriptors._descList]
_calc = MoleculeDescriptors.MolecularDescriptorCalculator(RDKIT_DESCS)

def smiles_to_desc(smiles_list):
    """200 RDKit physicochemical descriptors."""
    rows = []
    for smi in smiles_list:
        try:
            mol = Chem.MolFromSmiles(str(smi))
            rows.append(list(_calc.CalcDescriptors(mol)) if mol else [np.nan]*len(RDKIT_DESCS))
        except:
            rows.append([np.nan]*len(RDKIT_DESCS))
    df = pd.DataFrame(rows, columns=RDKIT_DESCS)
    # Drop zero-variance columns
    df = df.loc[:, df.std(ddof=0) > 0]
    return df

def smiles_to_fp(smiles_list, radius=2, nbits=1024):
    """Morgan ECFP4 fingerprints (1024 bits)."""
    fps = []
    for smi in smiles_list:
        try:
            mol = Chem.MolFromSmiles(str(smi))
            fp  = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits) if mol else None
            fps.append(list(fp) if fp else [0]*nbits)
        except:
            fps.append([0]*nbits)
    return pd.DataFrame(fps, columns=[f"fp_{i}" for i in range(nbits)])

def build_features(smiles_list):
    print("  Computing RDKit descriptors...", flush=True)
    df_d = smiles_to_desc(smiles_list)
    print(f"  Descriptors: {df_d.shape[1]} features")
    print("  Computing ECFP4 fingerprints...", flush=True)
    df_f = smiles_to_fp(smiles_list)
    X = np.hstack([df_d.values, df_f.values])
    names = list(df_d.columns) + list(df_f.columns)
    # Impute + scale descriptors only
    imp = SimpleImputer(strategy='median')
    X   = imp.fit_transform(X)
    scaler = StandardScaler()
    n_desc = df_d.shape[1]
    X[:, :n_desc] = scaler.fit_transform(X[:, :n_desc])
    print(f"  Feature matrix: {X.shape}")
    return X, names


# ══════════════════════════════════════════════════════════════
# 2. Model Definitions
# ══════════════════════════════════════════════════════════════
def get_models():
    models = {
        'RandomForest': RandomForestRegressor(
            n_estimators=300, max_features='sqrt',
            random_state=42, n_jobs=-1),
        'Ridge': Ridge(alpha=10.0),
    }
    if HAS_XGB:
        models['XGBoost'] = XGBRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0)
    else:
        models['GradBoosting'] = GradientBoostingRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42)
    return models


# ══════════════════════════════════════════════════════════════
# 3. Cross-Validation
# ══════════════════════════════════════════════════════════════
def run_cv(X, y, label="Model", n_splits=5):
    models  = get_models()
    cv_res  = {}
    kf      = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    best_model = None
    best_r2    = -999

    print(f"\n[CV] {label}  (n={len(y)}, features={X.shape[1]})")
    for name, mdl in models.items():
        scores = cross_validate(
            mdl, X, y, cv=kf,
            scoring=['r2','neg_root_mean_squared_error','neg_mean_absolute_error'],
            return_train_score=False, n_jobs=-1)
        r2   = scores['test_r2'].mean()
        rmse = -scores['test_neg_root_mean_squared_error'].mean()
        mae  = -scores['test_neg_mean_absolute_error'].mean()
        cv_res[name] = dict(
            R2_mean=r2,   R2_std=scores['test_r2'].std(),
            RMSE_mean=rmse, RMSE_std=scores['test_neg_root_mean_squared_error'].std(),
            MAE_mean=mae,   MAE_std=scores['test_neg_mean_absolute_error'].std())
        print(f"  {name:20s}: R²={r2:.3f}±{scores['test_r2'].std():.3f}  "
              f"RMSE={rmse:.4f}±{-scores['test_neg_root_mean_squared_error'].std():.4f}")
        if r2 > best_r2:
            best_r2    = r2
            best_name  = name
            best_model = mdl

    # Refit best on full data
    best_model.fit(X, y)
    print(f"  → Best: {best_name} (R²={best_r2:.3f})")
    return cv_res, best_model, best_name


# ══════════════════════════════════════════════════════════════
# 4. SHAP
# ══════════════════════════════════════════════════════════════
def run_shap_analysis(model, X, feat_names, label, max_display=25):
    if not HAS_SHAP:
        print("  SHAP not available — skipping")
        return None
    print(f"  Computing SHAP for {label}...")
    try:
        explainer   = shap.TreeExplainer(model)
        shap_vals   = explainer.shap_values(X)
    except Exception:
        explainer   = shap.KernelExplainer(model.predict, shap.sample(X, 100))
        shap_vals   = explainer.shap_values(X[:200])
        X           = X[:200]

    # Beeswarm
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_vals, X, feature_names=feat_names,
                      max_display=max_display, show=False)
    plt.title(f"SHAP — {label}", fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(FIG, f"shap_beeswarm_{label.replace(' ','_')}.pdf")
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.close()

    # Bar
    fig2, ax2 = plt.subplots(figsize=(9, 6))
    shap.summary_plot(shap_vals, X, feature_names=feat_names,
                      plot_type='bar', max_display=max_display, show=False)
    plt.title(f"SHAP Feature Importance — {label}", fontsize=12)
    plt.tight_layout()
    out2 = os.path.join(FIG, f"shap_bar_{label.replace(' ','_')}.pdf")
    plt.savefig(out2, bbox_inches='tight', dpi=150)
    plt.close()

    # Top features table
    mean_shap = np.abs(shap_vals).mean(axis=0)
    top_idx   = np.argsort(mean_shap)[::-1][:20]
    top_feat  = pd.DataFrame({
        'Feature': [feat_names[i] for i in top_idx],
        'MeanAbsSHAP': mean_shap[top_idx]
    })
    top_feat.to_csv(os.path.join(RES, f"shap_top20_{label.replace(' ','_')}.csv"), index=False)
    print(f"  SHAP plots saved → {FIG}")
    return shap_vals


# ══════════════════════════════════════════════════════════════
# 5. Figures
# ══════════════════════════════════════════════════════════════
def plot_model_comparison(cv1, cv2, label1, label2):
    """Bar chart comparing CV metrics for both models."""
    names = list(cv1.keys())
    metrics = ['R2_mean','RMSE_mean','MAE_mean']
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    titles = ['R² (higher=better)', 'RMSE (lower=better)', 'MAE (lower=better)']
    x = np.arange(len(names)); w = 0.35

    for ax, met, tit in zip(axes, metrics, titles):
        v1 = [cv1[n][met] for n in names]
        v2 = [cv2[n][met] for n in names]
        e1 = [cv1[n][met.replace('mean','std')] for n in names]
        e2 = [cv2[n][met.replace('mean','std')] for n in names]
        ax.bar(x-w/2, v1, w, yerr=e1, label=label1, color='steelblue',
               capsize=4, alpha=0.85, error_kw={'linewidth':1.2})
        ax.bar(x+w/2, v2, w, yerr=e2, label=label2, color='tomato',
               capsize=4, alpha=0.85, error_kw={'linewidth':1.2})
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha='right', fontsize=9)
        ax.set_title(tit, fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.suptitle('5-Fold CV: Ki-only vs COTS Model', fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(FIG, "fig_model_comparison_cv.pdf")
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  Saved: {out}")


def plot_cots_distribution(df_cots):
    """Figure 1: COTS distribution + reference opioids."""
    known = {
        'PJMPHNIQZUBGLI': ('fentanyl',      '#E74C3C'),
        'XWDZVIMQXRBQPQ': ('carfentanil',   '#8E44AD'),
        'BQJCRHHNABKAKU': ('morphine',      '#2980B9'),
        'RMRJXGBAOAMLHD': ('buprenorphine', '#27AE60'),
        'GGCSRJHRFKJKGK': ('sufentanil',    '#E67E22'),
    }
    ref_cots = {}
    if 'inchikey' in df_cots.columns:
        for prefix, (name, col) in known.items():
            row = df_cots[df_cots['inchikey'].str.startswith(prefix, na=False)]
            if len(row) > 0:
                ref_cots[name] = (row['COTS'].iloc[0], col)

    fig = plt.figure(figsize=(13, 5))
    gs  = gridspec.GridSpec(1, 2, width_ratios=[1.6, 1], wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # (A) Histogram
    ax1.hist(df_cots['COTS'].dropna(), bins=45, color='#3498DB',
             edgecolor='white', linewidth=0.4, alpha=0.85)
    for name, (cval, col) in ref_cots.items():
        ax1.axvline(cval, color=col, linewidth=1.8, linestyle='--',
                    label=f'{name} ({cval:.2f})')
    ax1.set_xlabel('COTS', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('(A) COTS Distribution', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=8, framealpha=0.7)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # (B) Reference bar
    if ref_cots:
        names_s = sorted(ref_cots, key=lambda k: ref_cots[k][0])
        vals_s  = [ref_cots[n][0] for n in names_s]
        cols_s  = [ref_cots[n][1] for n in names_s]
        bars = ax2.barh(names_s, vals_s, color=cols_s, alpha=0.85, height=0.55)
        for bar, v in zip(bars, vals_s):
            ax2.text(v+0.01, bar.get_y()+bar.get_height()/2,
                     f'{v:.3f}', va='center', fontsize=9)
        ax2.set_xlim(0, 1.05)
        ax2.set_xlabel('COTS', fontsize=11)
        ax2.set_title('(B) Reference Opioids', fontsize=12, fontweight='bold')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)

    out = os.path.join(FIG, "fig1_cots_distribution.pdf")
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  Saved: {out}")


def plot_spearman_scatter(y_ki, y_cots, shared_idx=None):
    """Correlation between Ki-only rank and COTS rank."""
    rho, pval = spearmanr(y_ki, y_cots)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_ki, y_cots, alpha=0.4, s=18, color='steelblue', edgecolors='none')
    ax.set_xlabel('pKi (Ki-only score)', fontsize=12)
    ax.set_ylabel('COTS (Ki + EC50)', fontsize=12)
    ax.set_title(f'Rank Correlation: Spearman ρ = {rho:.3f}  (p={pval:.2e})',
                 fontsize=11, fontweight='bold')
    # diagonal guide
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]),
            max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, 'k--', alpha=0.3, linewidth=1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    out = os.path.join(FIG, "fig_spearman_ki_vs_cots.pdf")
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  Saved: {out}  (ρ={rho:.3f})")
    return rho, pval


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("Opioid Toxicity Prediction — Two-Model Pipeline")
    print("=" * 60)

    # ── Load ─────────────────────────────────────────────────
    df = pd.read_csv(os.path.join(DATA, "chembl_mor_full.csv"))
    print(f"\n[Data] Loaded: {len(df)} molecules")

    # ── Compute pKi & pEC50 ──────────────────────────────────
    df['Ki_use'] = df['Ki'].fillna(df.get('IC50', pd.Series(dtype=float)))
    df['pKi']    = -np.log10(df['Ki_use'] * 1e-9)

    ec_col = 'EC50_combined' if 'EC50_combined' in df.columns else 'EC50'
    df['pEC50'] = -np.log10(df[ec_col] * 1e-9)

    df['pKi']  = df['pKi'].replace([np.inf,-np.inf], np.nan).clip(3, 12)
    df['pEC50']= df['pEC50'].replace([np.inf,-np.inf], np.nan).clip(3, 12)

    # ─────────────────────────────────────────────────────────
    # MODEL 1: Ki-only (pKi as target)
    # ─────────────────────────────────────────────────────────
    df_m1 = df.dropna(subset=['pKi','canonical_smiles']).copy()
    df_m1 = df_m1[df_m1['pKi'].between(3,12)].copy()
    print(f"\n[Model 1] Ki-only: n={len(df_m1)}")

    print("[Model 1] Building features...")
    X1, feat_names1 = build_features(df_m1['canonical_smiles'].tolist())
    y1 = df_m1['pKi'].values

    cv1, best1, best1_name = run_cv(X1, y1, label="Model-1 Ki-only")

    # ─────────────────────────────────────────────────────────
    # MODEL 2: COTS (Ki + EC50)
    # ─────────────────────────────────────────────────────────
    df_m2 = df.dropna(subset=['pKi','pEC50','canonical_smiles']).copy()
    df_m2 = df_m2[df_m2['pKi'].between(3,12) & df_m2['pEC50'].between(3,12)].copy()

    # COTS = weighted normalized pKi + pEC50
    scaler_ki   = MinMaxScaler()
    scaler_ec50 = MinMaxScaler()
    df_m2['pKi_n']   = scaler_ki.fit_transform(df_m2[['pKi']]).flatten()
    df_m2['pEC50_n'] = scaler_ec50.fit_transform(df_m2[['pEC50']]).flatten()
    df_m2['COTS']    = 0.5 * df_m2['pKi_n'] + 0.5 * df_m2['pEC50_n']

    print(f"\n[Model 2] COTS (Ki+EC50): n={len(df_m2)}")
    print(f"  COTS range: {df_m2['COTS'].min():.3f} – {df_m2['COTS'].max():.3f}")

    print("[Model 2] Building features...")
    X2, feat_names2 = build_features(df_m2['canonical_smiles'].tolist())
    y2 = df_m2['COTS'].values

    cv2, best2, best2_name = run_cv(X2, y2, label="Model-2 COTS")

    # ─────────────────────────────────────────────────────────
    # Figures
    # ─────────────────────────────────────────────────────────
    print("\n[Figures]")
    plot_cots_distribution(df_m2)
    plot_model_comparison(cv1, cv2, "Ki-only", "COTS")

    # Spearman: overlap molecules
    shared = df_m1.merge(df_m2[['canonical_smiles','COTS','pKi_n']],
                         on='canonical_smiles', how='inner')
    print(f"\n[Spearman] Shared molecules (Ki-only ∩ COTS): {len(shared)}")
    if len(shared) > 20:
        pki_shared   = shared['pKi'].values
        cots_shared  = shared['COTS'].values
        rho, pval    = plot_spearman_scatter(pki_shared, cots_shared)
    else:
        print("  Too few shared molecules for Spearman plot")
        rho, pval = None, None

    # SHAP
    print("\n[SHAP]")
    run_shap_analysis(best1, X1, feat_names1, "Ki-only")
    run_shap_analysis(best2, X2, feat_names2, "COTS")

    # ─────────────────────────────────────────────────────────
    # Save results
    # ─────────────────────────────────────────────────────────
    df_m2.to_csv(os.path.join(RES, "dataset_cots.csv"), index=False)
    df_m1[['canonical_smiles','inchikey','molecule_chembl_id','pKi']]\
        .to_csv(os.path.join(RES, "dataset_ki_only.csv"), index=False)

    # CV summary table
    rows = []
    for name in cv1:
        for model_tag, cv_dict in [("Ki-only", cv1), ("COTS", cv2)]:
            if name in cv_dict:
                r = cv_dict[name]
                rows.append({'Model': model_tag, 'Algorithm': name,
                             'R2': f"{r['R2_mean']:.3f}±{r['R2_std']:.3f}",
                             'RMSE': f"{r['RMSE_mean']:.4f}±{r['RMSE_std']:.4f}",
                             'MAE': f"{r['MAE_mean']:.4f}±{r['MAE_std']:.4f}"})
    pd.DataFrame(rows).to_csv(os.path.join(RES, "cv_summary.csv"), index=False)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Model 1 (Ki-only, n={len(df_m1)}):")
    best_r2_m1 = max(cv1[n]['R2_mean'] for n in cv1)
    print(f"    Best R² = {best_r2_m1:.3f}  ({best1_name})")
    print(f"  Model 2 (COTS, n={len(df_m2)}):")
    best_r2_m2 = max(cv2[n]['R2_mean'] for n in cv2)
    print(f"    Best R² = {best_r2_m2:.3f}  ({best2_name})")
    if rho is not None:
        print(f"  Spearman ρ (pKi vs COTS): {rho:.3f}  p={pval:.2e}")
    print(f"\n  Figures → {FIG}")
    print(f"  Results → {RES}")
