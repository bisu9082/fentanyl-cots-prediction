"""
analysis_main.py
─────────────────────────────────────────────────────────────────
Composite Opioid Toxicity Score (COTS) — Main Analysis Pipeline
─────────────────────────────────────────────────────────────────
Author : Ku (CBRN Defense Research Institute)
Created: 2026-03-31
─────────────────────────────────────────────────────────────────
Pipeline:
  1. Load curated ChEMBL MOR dataset
  2. Compute COTS (pKi + pEC50, weighted normalized)
  3. Generate RDKit descriptors + ECFP4 fingerprints
  4. Train XGBoost / RF / Ridge models
  5. 5-fold CV + external validation
  6. SHAP analysis and structural interpretation
  7. Save figures to ../figures/
─────────────────────────────────────────────────────────────────
"""

# ── Imports ────────────────────────────────────────────────────
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
warnings.filterwarnings('ignore')

from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, rdMolDescriptors
from rdkit.ML.Descriptors import MoleculeDescriptors

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import KFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import xgboost as xgb
import shap

# ── Paths ──────────────────────────────────────────────────────
DATA_DIR    = "../data"
FIGURE_DIR  = "../figures"
RESULTS_DIR = "../results"
os.makedirs(FIGURE_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════
# STEP 1: Load Data
# ══════════════════════════════════════════════════════════════
def load_data():
    df = pd.read_csv(os.path.join(DATA_DIR, "chembl_mor_full.csv"))
    print(f"[Load] {len(df)} molecules loaded")
    print(f"  Ki : {df['Ki'].notna().sum()}")
    print(f"  IC50: {df['IC50'].notna().sum()}")
    print(f"  EC50: {df['EC50'].notna().sum()}")
    return df


# ══════════════════════════════════════════════════════════════
# STEP 2: Compute COTS
# ══════════════════════════════════════════════════════════════
def compute_cots(df, w_ki=0.5, w_ec50=0.5, use_ic50_fallback=True):
    """
    Compute Composite Opioid Toxicity Score (COTS).

    Parameters
    ----------
    df : DataFrame with columns [Ki, IC50, EC50, canonical_smiles]
    w_ki   : weight for pKi (binding affinity)
    w_ec50 : weight for pEC50 (functional potency)
    use_ic50_fallback : if True, use IC50 when Ki is missing

    Returns
    -------
    df with added columns: pKi, pEC50, pKi_norm, pEC50_norm, COTS
    """
    df = df.copy()

    # pKi: prefer Ki, fallback to IC50
    if use_ic50_fallback:
        ki_val = df['Ki'].fillna(df.get('IC50', np.nan))
    else:
        ki_val = df['Ki']

    df['pKi']  = -np.log10(ki_val  * 1e-9)
    df['pEC50'] = -np.log10(df['EC50'] * 1e-9)

    # Replace inf/-inf from log(0)
    df['pKi']   = df['pKi'].replace([np.inf, -np.inf], np.nan)
    df['pEC50'] = df['pEC50'].replace([np.inf, -np.inf], np.nan)

    # Min-max normalization (fitted on full dataset)
    scaler_ki   = MinMaxScaler()
    scaler_ec50 = MinMaxScaler()

    ki_vals   = df['pKi'].dropna().values.reshape(-1, 1)
    ec50_vals = df['pEC50'].dropna().values.reshape(-1, 1)

    df.loc[df['pKi'].notna(),   'pKi_norm']   = scaler_ki.fit_transform(ki_vals).flatten()
    df.loc[df['pEC50'].notna(), 'pEC50_norm'] = scaler_ec50.fit_transform(ec50_vals).flatten()

    # COTS: equal weight by default
    both_mask = df['pKi_norm'].notna() & df['pEC50_norm'].notna()
    ki_only   = df['pKi_norm'].notna() & df['pEC50_norm'].isna()

    df.loc[both_mask, 'COTS'] = (
        w_ki   * df.loc[both_mask, 'pKi_norm'] +
        w_ec50 * df.loc[both_mask, 'pEC50_norm']
    )
    # For Ki-only: COTS = pKi_norm (single indicator)
    df.loc[ki_only, 'COTS'] = df.loc[ki_only, 'pKi_norm']
    df.loc[ki_only, 'COTS_type'] = 'Ki_only'
    df.loc[both_mask, 'COTS_type'] = 'Ki+EC50'

    n_both = both_mask.sum()
    n_ki   = ki_only.sum()
    print(f"[COTS] Ki+EC50: {n_both} | Ki-only: {n_ki} | total: {n_both+n_ki}")
    return df


# ══════════════════════════════════════════════════════════════
# STEP 3: Molecular Features
# ══════════════════════════════════════════════════════════════
def compute_descriptors(smiles_list):
    """Compute 200 RDKit physicochemical descriptors."""
    desc_names = [x[0] for x in Descriptors._descList]
    calculator = MoleculeDescriptors.MolecularDescriptorCalculator(desc_names)

    rows = []
    for smi in smiles_list:
        try:
            mol = Chem.MolFromSmiles(str(smi))
            if mol:
                rows.append(calculator.CalcDescriptors(mol))
            else:
                rows.append([np.nan] * len(desc_names))
        except:
            rows.append([np.nan] * len(desc_names))

    df_desc = pd.DataFrame(rows, columns=desc_names)
    # Remove constant / near-constant columns
    df_desc = df_desc.loc[:, df_desc.std() > 0]
    # Impute with median
    df_desc = df_desc.fillna(df_desc.median())
    return df_desc


def compute_fingerprints(smiles_list, radius=2, nbits=2048):
    """Compute Morgan (ECFP4) fingerprints."""
    fps = []
    for smi in smiles_list:
        try:
            mol = Chem.MolFromSmiles(str(smi))
            if mol:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
                fps.append(list(fp))
            else:
                fps.append([0] * nbits)
        except:
            fps.append([0] * nbits)

    cols = [f"ecfp4_{i}" for i in range(nbits)]
    return pd.DataFrame(fps, columns=cols)


# ══════════════════════════════════════════════════════════════
# STEP 4: Model Training
# ══════════════════════════════════════════════════════════════
def train_models(X, y, cv_folds=5, random_state=42):
    """Train XGBoost, RF, Ridge with CV."""
    models = {
        'XGBoost': xgb.XGBRegressor(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=random_state, verbosity=0
        ),
        'RandomForest': RandomForestRegressor(
            n_estimators=500, max_depth=None,
            random_state=random_state, n_jobs=-1
        ),
        'Ridge': Ridge(alpha=1.0)
    }

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    results = {}

    for name, model in models.items():
        r2s, rmses, maes = [], [], []
        for train_idx, val_idx in kf.split(X):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)
            r2s.append(r2_score(y_val, y_pred))
            rmses.append(np.sqrt(mean_squared_error(y_val, y_pred)))
            maes.append(mean_absolute_error(y_val, y_pred))

        results[name] = {
            'R2_mean': np.mean(r2s),   'R2_std': np.std(r2s),
            'RMSE_mean': np.mean(rmses), 'RMSE_std': np.std(rmses),
            'MAE_mean': np.mean(maes),  'MAE_std': np.std(maes)
        }
        print(f"  [{name}] R²={np.mean(r2s):.3f}±{np.std(r2s):.3f} "
              f"RMSE={np.mean(rmses):.3f}±{np.std(rmses):.3f}")

    # Refit best model (XGBoost) on full data
    models['XGBoost'].fit(X, y)
    return models, results


# ══════════════════════════════════════════════════════════════
# STEP 5: SHAP Analysis
# ══════════════════════════════════════════════════════════════
def run_shap(model, X, feature_names, max_display=20):
    """Compute SHAP values and save plots."""
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Beeswarm plot (global summary)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values, X, feature_names=feature_names,
        max_display=max_display, show=False
    )
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, "fig_shap_beeswarm.pdf"), bbox_inches='tight')
    plt.close()
    print(f"[SHAP] Beeswarm plot saved")

    # Bar chart (mean |SHAP|)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, X, feature_names=feature_names,
        plot_type='bar', max_display=max_display, show=False
    )
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, "fig_shap_bar.pdf"), bbox_inches='tight')
    plt.close()
    print(f"[SHAP] Bar plot saved")

    return shap_values


# ══════════════════════════════════════════════════════════════
# STEP 6: Figure — COTS Distribution
# ══════════════════════════════════════════════════════════════
def plot_cots_distribution(df_cots, known_opioids=None):
    """Figure 1: COTS histogram + reference compound annotations."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # (A) Histogram
    ax = axes[0]
    ax.hist(df_cots['COTS'].dropna(), bins=40, color='steelblue',
            edgecolor='white', linewidth=0.5, alpha=0.85)
    ax.set_xlabel('COTS', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('(A) COTS Distribution', fontsize=13, fontweight='bold')

    # Fentanyl reference line
    if known_opioids and 'fentanyl' in known_opioids:
        ax.axvline(known_opioids['fentanyl'], color='red',
                   linestyle='--', linewidth=1.5, label='fentanyl')
        ax.legend()

    # (B) Reference compound scatter
    ax2 = axes[1]
    if known_opioids:
        colors = {'carfentanil': 'red', 'fentanyl': 'orange',
                  'morphine': 'royalblue', 'buprenorphine': 'green',
                  'naloxone': 'gray'}
        for name, cots_val in sorted(known_opioids.items(), key=lambda x: x[1]):
            c = colors.get(name, 'black')
            ax2.barh(name, cots_val, color=c, alpha=0.8)
        ax2.set_xlabel('COTS', fontsize=12)
        ax2.set_title('(B) Reference Opioids', fontsize=13, fontweight='bold')
        ax2.set_xlim(0, 1)

    plt.tight_layout()
    out = os.path.join(FIGURE_DIR, "fig1_cots_distribution.pdf")
    plt.savefig(out, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[Figure] Saved: {out}")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("COTS Pipeline — Start")
    print("=" * 60)

    # 1. Load
    df = load_data()

    # 2. COTS
    df = compute_cots(df, w_ki=0.5, w_ec50=0.5)
    df_cots = df.dropna(subset=['COTS', 'canonical_smiles']).copy()
    print(f"  COTS 계산 완료: {len(df_cots)}개")

    # 3. Features
    print("\n[Features] RDKit descriptors...")
    df_desc = compute_descriptors(df_cots['canonical_smiles'].tolist())
    print(f"  Descriptor shape: {df_desc.shape}")

    print("[Features] ECFP4 fingerprints...")
    df_fp = compute_fingerprints(df_cots['canonical_smiles'].tolist())
    print(f"  Fingerprint shape: {df_fp.shape}")

    # Combined features (descriptors + fingerprints)
    X_desc = StandardScaler().fit_transform(df_desc.values)
    X_fp   = df_fp.values
    X_all  = np.hstack([X_desc, X_fp])
    y      = df_cots['COTS'].values
    feat_names = list(df_desc.columns) + list(df_fp.columns)

    print(f"  Final feature matrix: {X_all.shape}")

    # 4. Train
    print("\n[Models] 5-fold CV...")
    models, cv_results = train_models(X_all, y)

    # Save CV results
    pd.DataFrame(cv_results).T.to_csv(
        os.path.join(RESULTS_DIR, "cv_results.csv"))
    print("  CV results saved")

    # 5. SHAP
    print("\n[SHAP] Computing...")
    shap_values = run_shap(models['XGBoost'], X_all, feat_names)

    # 6. Figures
    print("\n[Figures] Plotting...")
    # Collect known opioid COTS for reference panel
    known_ik = {
        'fentanyl':     'PJMPHNIQZUBGLI',
        'carfentanil':  'XWDZVIMQXRBQPQ',
        'morphine':     'BQJCRHHNABKAKU',
        'buprenorphine':'RMRJXGBAOAMLHD',
        'naloxone':     'UIQGJKADNOSDQC',
    }
    known_cots = {}
    for name, prefix in known_ik.items():
        row = df_cots[df_cots['inchikey'].str.startswith(prefix, na=False)]
        if len(row) > 0:
            known_cots[name] = row['COTS'].values[0]

    plot_cots_distribution(df_cots, known_cots)

    # 7. Save processed dataset
    df_cots.to_csv(os.path.join(RESULTS_DIR, "dataset_with_cots.csv"), index=False)
    print(f"\n[Done] Dataset saved to results/dataset_with_cots.csv")
    print("=" * 60)
