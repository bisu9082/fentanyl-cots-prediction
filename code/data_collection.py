"""
data_collection.py
─────────────────────────────────────────────────────────────────
Data Collection Pipeline: ChEMBL + PubChem
─────────────────────────────────────────────────────────────────
Run this script to (re)collect all raw data.
Output: data/chembl_mor_full.csv, data/pubchem_analogs_full.csv
─────────────────────────────────────────────────────────────────
"""

import requests, pandas as pd, time, warnings, numpy as np
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchi, MolToInchiKey
warnings.filterwarnings('ignore')

DATA_DIR = "../data"
import os; os.makedirs(DATA_DIR, exist_ok=True)


# ── 1. ChEMBL MOR ─────────────────────────────────────────────
def collect_chembl_mor():
    """Collect Ki, IC50, EC50, Emax from ChEMBL MOR targets."""
    BASE   = "https://www.ebi.ac.uk/chembl/api/data/activity"
    TARGETS = ["CHEMBL270", "CHEMBL2858"]   # Human MOR + Mu-type MOR
    TYPES   = "Ki,IC50,EC50,Emax,Efficacy"

    all_acts = []
    for target in TARGETS:
        params = {
            "target_chembl_id": target,
            "standard_type__in": TYPES,
            "standard_value__isnull": "false",
            "format": "json", "limit": 1000, "offset": 0
        }
        page = 1
        while True:
            r = requests.get(BASE, params=params, timeout=30)
            d = r.json()
            acts = d.get("activities", [])
            if page == 1:
                print(f"  {target}: {d['page_meta']['total_count']} records")
            all_acts.extend(acts)
            if not d.get("page_meta", {}).get("next"):
                break
            params["offset"] += 1000; page += 1; time.sleep(0.3)

    df = pd.DataFrame(all_acts)
    cols = ['molecule_chembl_id', 'canonical_smiles', 'standard_type',
            'standard_value', 'standard_units', 'pchembl_value',
            'assay_chembl_id', 'data_validity_comment', 'document_year']
    df = df[[c for c in cols if c in df.columns]].copy()
    df['standard_value'] = pd.to_numeric(df['standard_value'], errors='coerce')
    df['pchembl_value']  = pd.to_numeric(df['pchembl_value'],  errors='coerce')

    # Filter: nM only, no validity issues
    df = df[df['standard_units'] == 'nM']
    if 'data_validity_comment' in df.columns:
        df = df[df['data_validity_comment'].isna()]

    # Aggregate per molecule (median)
    pivot = df.dropna(subset=['canonical_smiles', 'standard_value']) \
              .groupby(['canonical_smiles', 'standard_type'])['standard_value'] \
              .median().unstack().reset_index()

    # pChEMBL Ki
    pkb = df[df['standard_type'] == 'Ki'] \
            .dropna(subset=['canonical_smiles', 'pchembl_value']) \
            .groupby('canonical_smiles')['pchembl_value'].median() \
            .reset_index().rename(columns={'pchembl_value': 'pchembl_ki'})
    mol_ids = df.dropna(subset=['canonical_smiles']) \
                .groupby('canonical_smiles')['molecule_chembl_id'].first().reset_index()

    pivot = pivot.merge(pkb,     on='canonical_smiles', how='left')
    pivot = pivot.merge(mol_ids, on='canonical_smiles', how='left')

    # InChIKey
    def smiles2ik(smi):
        try:
            mol = Chem.MolFromSmiles(str(smi))
            return MolToInchiKey(mol) if mol else ''
        except: return ''

    pivot['inchikey'] = [smiles2ik(s) for s in pivot['canonical_smiles']]

    out = f"{DATA_DIR}/chembl_mor_full.csv"
    pivot.to_csv(out, index=False)
    print(f"  Saved: {out} ({len(pivot)} molecules)")
    return pivot


# ── 2. PubChem Fentanyl Analogs ───────────────────────────────
def collect_pubchem_analogs(fentanyl_cid=3345, threshold=75, max_records=5000):
    """Collect structurally similar compounds to fentanyl from PubChem."""
    url_sim = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/"
        f"fastsimilarity_2d/cid/{fentanyl_cid}/cids/JSON"
        f"?Threshold={threshold}&MaxRecords={max_records}"
    )
    sim_cids = requests.get(url_sim, timeout=60).json() \
                       .get('IdentifierList', {}).get('CID', [])
    print(f"  Similarity CIDs (T≥{threshold}): {len(sim_cids)}")

    all_data = []
    for i in range(0, len(sim_cids), 100):
        batch = sim_cids[i:i+100]
        cid_str = ','.join(map(str, batch))
        url = (
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid_str}"
            f"/property/CanonicalSMILES,InChIKey,MolecularWeight,MolecularFormula/JSON"
        )
        try:
            props = requests.get(url, timeout=20).json() \
                            .get('PropertyTable', {}).get('Properties', [])
            for p in props:
                smi = (p.get('CanonicalSMILES') or
                       p.get('ConnectivitySMILES') or
                       p.get('SMILES', ''))
                mw  = float(p.get('MolecularWeight', 0) or 0)
                mol = Chem.MolFromSmiles(smi) if smi else None
                all_data.append({
                    'pubchem_cid': p.get('CID'),
                    'smiles':      smi,
                    'inchikey':    p.get('InChIKey', ''),
                    'mw':          mw,
                    'formula':     p.get('MolecularFormula', ''),
                    'valid':       mol is not None
                })
        except Exception as e:
            print(f"  Batch {i//100} error: {e}")
        time.sleep(0.4)

    df = pd.DataFrame(all_data)
    df_clean = df[df['valid'] & (df['mw'] >= 150) & (df['mw'] <= 800)] \
                 .drop(columns=['valid']).copy()

    out = f"{DATA_DIR}/pubchem_analogs_full.csv"
    df_clean.to_csv(out, index=False)
    print(f"  Saved: {out} ({len(df_clean)} compounds)")
    return df_clean


# ── Main ───────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("Data Collection Pipeline")
    print("=" * 55)

    print("\n[1] ChEMBL MOR bioactivity...")
    df_chembl = collect_chembl_mor()

    print("\n[2] PubChem fentanyl analogs...")
    df_pubchem = collect_pubchem_analogs()

    print("\n[Summary]")
    print(f"  ChEMBL MOR : {len(df_chembl)} unique molecules")
    print(f"  PubChem    : {len(df_pubchem)} analogs (Tanimoto≥0.75)")
    print("\nDone.")
