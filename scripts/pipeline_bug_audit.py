"""
pipeline_bug_audit.py -- Pipeline Bug Scope Audit + RF-500 Overfitting Diagnosis
=================================================================================

BUG: All calibration experiments used train-internal holdout (random 30% of
1200 complexes from LBA train) instead of the real LBA-30 test set (n=490).
When switched to the real test set, RF-500 Interaction jumped from +0.005 (ns)
to +0.044 (significant, CI [+0.014, +0.074]).

THIS SCRIPT DOES THREE THINGS:
  Part 1: Audit EVERY script's data source (train holdout vs real test)
  Part 2: RF-500 overfitting diagnosis (learning curves + 5-fold CV)
          on the real test set, exactly matching GBDT's diagnosis
  Part 3: Diagnose WHY the real test shows stronger signal
          (compare R^2_add between holdout/test; oracle vs reality)

RED LINES:
  - Do NOT treat +0.044 as confirmed until overfitting ruled out
  - If CV Interaction collapses to noise: +0.044 is spurious
  - If R^2_add is lower on real test: report as explanation, not celebration
  - Honest about ALL findings, even if they undermine the positive result

Output: results/pipeline_bug_audit/
"""

import json, sys, time, warnings
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))
from src.data import load_atom3d_split

ELEMENTS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
warnings.filterwarnings("ignore")

OUT_DIR = PROJ / "results" / "pipeline_bug_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════

CUTOFF = 12.0
MIN_SAMPLES_LEAF = 5
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42

# ═══════════════════════════════════════════════════════════════
# Core metrics
# ═══════════════════════════════════════════════════════════════

def true_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

def pearsonr(y_true, y_pred):
    xm = y_true - y_true.mean(); ym = y_pred - y_pred.mean()
    denom = np.sqrt((xm*xm).sum() * (ym*ym).sum())
    return float((xm*ym).sum()/denom) if denom > 0 else float("nan")

def bootstrap_interaction_ci(y_test, yhat_full, yhat_add, n_boot=2000, seed=42):
    n = len(y_test); idx = np.arange(n); rng = np.random.RandomState(seed)
    obs = true_r2(y_test, yhat_full) - true_r2(y_test, yhat_add)
    reps = np.zeros(n_boot)
    for i in range(n_boot):
        ix = rng.choice(idx, size=n, replace=True)
        reps[i] = true_r2(y_test[ix], yhat_full[ix]) - true_r2(y_test[ix], yhat_add[ix])
    ci = np.percentile(reps, [2.5, 97.5])
    return {"obs": float(obs), "ci_low": float(ci[0]), "ci_high": float(ci[1]),
            "se": float(np.std(reps))}

# ═══════════════════════════════════════════════════════════════
# Feature extraction
# ═══════════════════════════════════════════════════════════════

def extract_self_contact_features(complexes, side="ligand", cutoff=12.0):
    idx_map = {e: i for i, e in enumerate(ELEMENTS)}
    pairs = [(a, b) for a in ELEMENTS for b in ELEMENTS if idx_map[a] <= idx_map[b]]
    feats = np.zeros((len(complexes), 45), dtype=np.float64)
    for k, cpx in enumerate(complexes):
        atoms = ([a for a in cpx.ligand_atoms if a.element in ELEMENTS]
                 if side == "ligand" else
                 [a for a in cpx.protein_atoms if a.element in ELEMENTS])
        counts = {p: 0 for p in pairs}
        n = len(atoms)
        for i in range(n):
            ci = atoms[i].coord
            for j in range(i+1, n):
                if np.linalg.norm(ci - atoms[j].coord) <= cutoff:
                    e1, e2 = atoms[i].element, atoms[j].element
                    key = (e1, e2) if idx_map[e1] <= idx_map[e2] else (e2, e1)
                    counts[key] += 1
        for pi, p in enumerate(pairs):
            feats[k, pi] = counts[p]
    return feats

def extract_cross_contact_features(complexes, cutoff=12.0):
    feats = np.zeros((len(complexes), 81), dtype=np.float64)
    emap = {e: i for i, e in enumerate(ELEMENTS)}
    for k, cpx in enumerate(complexes):
        counts = {}
        for P in cpx.protein_atoms:
            if P.element not in ELEMENTS: continue
            for L in cpx.ligand_atoms:
                if L.element not in ELEMENTS: continue
                if np.linalg.norm(P.coord - L.coord) <= cutoff:
                    counts[(P.element, L.element)] = counts.get((P.element, L.element), 0) + 1
        for p in ELEMENTS:
            for l in ELEMENTS:
                feats[k, emap[p]*9 + emap[l]] = counts.get((p, l), 0)
    return feats

# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--lba-dir", type=str, default="data/lba")
    parser.add_argument("--n-train", type=int, default=2500)
    parser.add_argument("--n-holdout", type=int, default=1200)
    args = parser.parse_args()

    print("=" * 70)
    print("  PIPELINE BUG AUDIT + RF-500 OVERFITTING DIAGNOSIS")
    print("=" * 70)

    # ═══════════════════════════════════════════════════════════
    # PART 1: BUG SCOPE AUDIT
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"  PART 1: BUG SCOPE AUDIT")
    print(f"  Which experiments used train holdout vs real LBA-30 test?")
    print(f"{'='*70}")

    audit_table = [
        # (script, which_split, evaluation, category, note)
        ("nested_interaction.py", "train only (1200, 70/30)", "train holdout (n=360)", "CALIBRATION", "Gate checks, non-nesting trap, real Interaction"),
        ("positive_control_purity.py", "train only (1200, 70/30)", "train holdout (n=360)", "CALIBRATION", "Method A/B positive controls, contamination diagnosis"),
        ("power_analysis_definitive.py", "train only (1200, 70/30)", "train holdout (n=360)", "POWER", "MDES estimate, power curves"),
        ("estimator_ladder.py", "train only (1200, 70/30)", "train holdout (n=360)", "POWER", "Estimator ladder + oracle injection v1"),
        ("power_analysis.py", "train only (N/A)", "train holdout", "POWER (OLD)", "v1 power, obsolete"),
        ("power_analysis_v2.py", "train only (N/A)", "train holdout", "POWER (OLD)", "v2 with corrected descriptors"),
        ("power_analysis_v3_rf.py", "train only (N/A)", "train holdout", "POWER (OLD)", "RF-fusion attempt, obsolete"),
        ("variance_partition.py", "train only (N/A)", "train holdout", "CALIBRATION (OLD)", "v1 with descriptor bug"),
        ("self_contact_coupling_audit.py", "train only (1200, 70/30)", "train holdout (n=360)", "DESCRIPTIVE", "CCA, coupling quantification. Descriptive, less affected"),
        ("decoy_positive_control.py", "train only (1200)", "N/A (classification)", "CONTROL", "Creates decoy pairs from train data. No external test needed."),
        ("semisynthetic_control.py", "train only (N/A)", "N/A (synthetic)", "CONTROL (OLD)", "Semi-synthetic label experiment"),
        ("n490_reanalysis.py", "train (2500) + test (490)", "LBA-30 test (n=490)", "CORRECT", "ONLY script using real test set"),
        ("run_benchmark.py", "train + val + test", "LBA-30 test (n=490)", "CORRECT", "Original benchmark, correctly uses test"),
        ("run_cnn3d_verify.py", "train + val + test", "LBA-30 test (n=490)", "CORRECT", "CNN3D verification"),
        ("run_residual_experiment.py", "train + val + test", "LBA-30 test (n=490)", "CORRECT", "Residual learning"),
        ("bootstrap_significance.py", "train + test", "LBA-30 test (n=490)", "CORRECT", "Bootstrap significance"),
        ("leakage_probe.py", "train + test", "LBA-30 test (n=490)", "CORRECT", "Sequence leakage"),
        ("tune_gnn.py", "train + val + test", "LBA-30 test (n=490)", "CORRECT", "GNN tuning"),
    ]

    print(f"\n  {'Script':<35s} {'Data Source':<25s} {'Eval Set':<22s} {'Category':<16s} {'Status':<8s}")
    print(f"  {'-'*106}")
    for script, source, evalset, cat, note in audit_table:
        status = "CORRECT" if cat == "CORRECT" else ("AFFECTED" if cat in ("CALIBRATION", "POWER") else "OK")
        print(f"  {script:<35s} {source:<25s} {evalset:<22s} {cat:<16s} {status:<8s}")

    print(f"\n  KEY FINDINGS:")
    print(f"    - ALL calibration experiments used train-internal holdout")
    print(f"    - ALL power analyses used train-internal holdout")
    print(f"    - The coupling audit (descriptive) used train holdout (less affected)")
    print(f"    - Decoy positive control creates pairs from train (no external test needed)")
    print(f"    - Only n490_reanalysis.py used the real LBA-30 test set")
    print(f"    - Original benchmark scripts (run_benchmark.py, etc.) correctly used test")

    print(f"\n  AFFECTED CONCLUSIONS (require re-verification on real test):")
    print(f"    1. Non-nesting trap: Interaction shift -0.095 -> +0.024 (+0.119)")
    print(f"    2. Gate checks: Positive +0.020 (sig), Negative +0.024 (ns)")
    print(f"    3. Real LBA Interaction: +0.005 (ns) -> NOW +0.044 (sig) at n=490")
    print(f"    4. MDES: 0.061 (based on n=360 holdout)")
    print(f"    5. Estimator ladder: all-ns at n=360 -> RF-500 sig at n=490")
    print(f"    6. Positive control purity: Method A/B contamination diagnoses")

    # ═══════════════════════════════════════════════════════════
    # Load data for Parts 2-3
    # ═══════════════════════════════════════════════════════════
    print(f"\n[Loading data for Parts 2-3...]")

    # Real test set
    t0 = time.time()
    dataset_train = load_atom3d_split(args.lba_dir, "train")
    print(f"  LBA train: {len(dataset_train.complexes)} complexes ({time.time()-t0:.0f}s)")

    t1 = time.time()
    dataset_test = load_atom3d_split(args.lba_dir, "test")
    print(f"  LBA test:  {len(dataset_test.complexes)} complexes ({time.time()-t1:.0f}s)")

    # Training subsample (matching n490_reanalysis)
    rng_tr = np.random.RandomState(123)
    tr_idx = rng_tr.choice(len(dataset_train.complexes), size=args.n_train, replace=False)
    train_cpx = [dataset_train.complexes[i] for i in tr_idx]
    y_train = np.array([dataset_train.labels[i] for i in tr_idx], dtype=float)

    # Test = real LBA test
    test_cpx = dataset_test.complexes
    y_test = dataset_test.labels

    # Also load the old holdout setup for comparison
    rng_ho = np.random.RandomState(123)
    ho_idx = rng_ho.choice(len(dataset_train.complexes), size=args.n_holdout, replace=False)
    n_ho_train = int(args.n_holdout * 0.70)
    ho_perm = rng_ho.permutation(args.n_holdout)
    ho_train_idx = ho_perm[:n_ho_train]
    ho_test_idx = ho_perm[n_ho_train:]
    ho_train_cpx = [dataset_train.complexes[i] for i in ho_idx[ho_train_idx]]
    ho_test_cpx = [dataset_train.complexes[i] for i in ho_idx[ho_test_idx]]
    y_ho_train = np.array([dataset_train.labels[i] for i in ho_idx[ho_train_idx]], dtype=float)
    y_ho_test = np.array([dataset_train.labels[i] for i in ho_idx[ho_test_idx]], dtype=float)

    print(f"  Real test:  n_train={len(train_cpx)}, n_test={len(test_cpx)}")
    print(f"  Holdout:    n_train={len(ho_train_cpx)}, n_test={len(ho_test_cpx)}")

    # Extract features for BOTH setups
    print(f"\n[Extracting features for all complexes...]")
    all_real = train_cpx + test_cpx
    all_holdout = ho_train_cpx + ho_test_cpx

    t0 = time.time()
    # Real setup
    XL_real = extract_self_contact_features(all_real, side="ligand")
    XP_real = extract_self_contact_features(all_real, side="protein")
    XC_real = extract_cross_contact_features(all_real)
    X_add_real = np.column_stack([XL_real, XP_real])
    X_full_real = np.column_stack([X_add_real, XC_real])
    nr = len(train_cpx)
    X_add_tr_real = X_add_real[:nr]; X_add_te_real = X_add_real[nr:]
    X_full_tr_real = X_full_real[:nr]; X_full_te_real = X_full_real[nr:]
    print(f"  Real setup features: {X_add_real.shape} ({time.time()-t0:.0f}s)")

    # Holdout setup
    t0 = time.time()
    XL_ho = extract_self_contact_features(all_holdout, side="ligand")
    XP_ho = extract_self_contact_features(all_holdout, side="protein")
    XC_ho = extract_cross_contact_features(all_holdout)
    X_add_ho = np.column_stack([XL_ho, XP_ho])
    X_full_ho = np.column_stack([X_add_ho, XC_ho])
    nh = len(ho_train_cpx)
    X_add_tr_ho = X_add_ho[:nh]; X_add_te_ho = X_add_ho[nh:]
    X_full_tr_ho = X_full_ho[:nh]; X_full_te_ho = X_full_ho[nh:]
    print(f"  Holdout setup features: {X_add_ho.shape} ({time.time()-t0:.0f}s)")

    # ═══════════════════════════════════════════════════════════
    # PART 2: RF-500 OVERFITTING DIAGNOSIS (on real test set)
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"  PART 2: RF-500 OVERFITTING DIAGNOSIS (real test, n_train={nr}, n_test={len(test_cpx)})")
    print(f"{'='*70}")

    # --- 2a. Learning curves ---
    print(f"\n  2a. RF-500 learning curves (varying n_estimators):")
    n_est_list = [10, 25, 50, 100, 200, 300, 500]
    rf_curve = {"n_estimators": [], "train_r2_add": [], "train_r2_full": [],
                "test_r2_add": [], "test_r2_full": [], "interaction": []}

    for n_est in n_est_list:
        rf_add = RandomForestRegressor(
            n_estimators=n_est, random_state=0, n_jobs=-1,
            min_samples_leaf=MIN_SAMPLES_LEAF)
        rf_full = RandomForestRegressor(
            n_estimators=n_est, random_state=0, n_jobs=-1,
            min_samples_leaf=MIN_SAMPLES_LEAF)

        rf_add.fit(X_add_tr_real, y_train)
        rf_full.fit(X_full_tr_real, y_train)

        tr_r2a = true_r2(y_train, rf_add.predict(X_add_tr_real))
        tr_r2f = true_r2(y_train, rf_full.predict(X_full_tr_real))
        te_r2a = true_r2(y_test, rf_add.predict(X_add_te_real))
        te_r2f = true_r2(y_test, rf_full.predict(X_full_te_real))

        rf_curve["n_estimators"].append(n_est)
        rf_curve["train_r2_add"].append(float(tr_r2a))
        rf_curve["train_r2_full"].append(float(tr_r2f))
        rf_curve["test_r2_add"].append(float(te_r2a))
        rf_curve["test_r2_full"].append(float(te_r2f))
        rf_curve["interaction"].append(float(te_r2f - te_r2a))

        print(f"    n_est={n_est:3d}: train R^2_add={tr_r2a:.4f}, train R^2_full={tr_r2f:.4f}, "
              f"test R^2_add={te_r2a:.4f}, test R^2_full={te_r2f:.4f}, Int={te_r2f-te_r2a:+.4f}")

    rf_train_test_gap = rf_curve["train_r2_full"][-1] - rf_curve["test_r2_full"][-1]

    # --- 2b. 5-fold CV ---
    print(f"\n  2b. RF-500 5-fold CV Interaction:")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    rf_cv_interactions = []
    rf_cv_r2a = []
    rf_cv_r2f = []

    for fold, (cv_tr, cv_val) in enumerate(kf.split(X_add_tr_real)):
        rf_add = RandomForestRegressor(
            n_estimators=500, random_state=0, n_jobs=-1,
            min_samples_leaf=MIN_SAMPLES_LEAF)
        rf_full = RandomForestRegressor(
            n_estimators=500, random_state=0, n_jobs=-1,
            min_samples_leaf=MIN_SAMPLES_LEAF)

        rf_add.fit(X_add_tr_real[cv_tr], y_train[cv_tr])
        rf_full.fit(X_full_tr_real[cv_tr], y_train[cv_tr])

        r2a = true_r2(y_train[cv_val], rf_add.predict(X_add_tr_real[cv_val]))
        r2f = true_r2(y_train[cv_val], rf_full.predict(X_full_tr_real[cv_val]))
        cv_int = r2f - r2a
        rf_cv_interactions.append(cv_int)
        rf_cv_r2a.append(r2a)
        rf_cv_r2f.append(r2f)
        print(f"    Fold {fold+1}: R^2_add={r2a:.4f}, R^2_full={r2f:.4f}, Int={cv_int:+.4f}")

    rf_cv_mean = float(np.mean(rf_cv_interactions))
    rf_cv_std = float(np.std(rf_cv_interactions))
    rf_cv_se = float(rf_cv_std / np.sqrt(5))
    print(f"    CV Interaction: mean={rf_cv_mean:+.4f}, std={rf_cv_std:.4f}, SE={rf_cv_se:.4f}")

    # --- 2c. Full model with bootstrap CI ---
    print(f"\n  2c. RF-500 full evaluation with bootstrap CI:")
    rf_add = RandomForestRegressor(
        n_estimators=500, random_state=0, n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF)
    rf_full = RandomForestRegressor(
        n_estimators=500, random_state=0, n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF)

    rf_add.fit(X_add_tr_real, y_train)
    rf_full.fit(X_full_tr_real, y_train)
    yhat_add = rf_add.predict(X_add_te_real)
    yhat_full = rf_full.predict(X_full_te_real)

    boot = bootstrap_interaction_ci(y_test, yhat_full, yhat_add, N_BOOTSTRAP, BOOTSTRAP_SEED)
    r2a = true_r2(y_test, yhat_add)
    r2f = true_r2(y_test, yhat_full)
    interaction = r2f - r2a
    print(f"    R^2_add={r2a:.4f}, R^2_full={r2f:.4f}, Interaction={interaction:+.4f}")
    print(f"    95% CI: [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]")
    print(f"    Significant: {boot['ci_low'] > 0}")

    # --- 2d. RF-100 comparison ---
    print(f"\n  2d. RF-100 comparison:")
    rf100_add = RandomForestRegressor(
        n_estimators=100, random_state=0, n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF)
    rf100_full = RandomForestRegressor(
        n_estimators=100, random_state=0, n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF)
    rf100_add.fit(X_add_tr_real, y_train)
    rf100_full.fit(X_full_tr_real, y_train)
    yhat100_add = rf100_add.predict(X_add_te_real)
    yhat100_full = rf100_full.predict(X_full_te_real)
    boot100 = bootstrap_interaction_ci(y_test, yhat100_full, yhat100_add, N_BOOTSTRAP, BOOTSTRAP_SEED)
    print(f"    RF-100: Interaction={boot100['obs']:+.4f}, CI=[{boot100['ci_low']:+.4f}, {boot100['ci_high']:+.4f}], "
          f"Sig={boot100['ci_low'] > 0}")

    # --- 2e. RF-500 overfitting verdict ---
    print(f"\n  2e. RF-500 Overfitting Verdict:")
    print(f"    Train-test R^2_full gap (n_est=500): {rf_train_test_gap:.4f}")
    print(f"    CV Interaction: {rf_cv_mean:+.4f} +/- {rf_cv_std:.4f}")
    print(f"    Interaction stability (std across n_est): {np.std(rf_curve['interaction']):.4f}")
    print(f"    Test Interaction (full data): {interaction:+.4f}, CI=[{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]")

    rf_overfitting = rf_train_test_gap > 0.4
    rf_cv_positive = rf_cv_mean > rf_cv_se  # CV mean > 1 SE above zero
    rf_cv_stable = rf_cv_std < 0.03

    print(f"\n    Overfitting detected (gap > 0.4): {rf_overfitting}")
    print(f"    CV Interaction > SE: {rf_cv_positive} (mean={rf_cv_mean:+.4f}, SE={rf_cv_se:+.4f})")
    print(f"    CV stable (std < 0.03): {rf_cv_stable} (std={rf_cv_std:+.4f})")

    if rf_overfitting and not rf_cv_positive:
        print(f"\n    >>> VERDICT: +{interaction:+.4f} is LIKELY OVERFITTING NOISE.")
        print(f"    >>> Train-test gap {rf_train_test_gap:.3f} indicates overfitting;")
        print(f"    >>> CV Interaction {rf_cv_mean:+.4f} +/- {rf_cv_std:.4f} does not")
        print(f"    >>> robustly exclude zero. The significant CI on the full test")
        print(f"    >>> set may be a false positive driven by high-capacity RF.")
        print(f"    >>> Recommendation: INCONCLUSIVE. Do not cite +0.044 as real.")
    elif rf_overfitting and rf_cv_positive and rf_cv_stable:
        print(f"\n    >>> VERDICT: MIXED. Overfitting present but CV consistently positive.")
        print(f"    >>> +{interaction:+.4f} may be partially real but magnitude is uncertain.")
    elif not rf_overfitting and rf_cv_positive:
        print(f"\n    >>> VERDICT: +{interaction:+.4f} IS LIKELY REAL.")
        print(f"    >>> No severe overfitting, CV consistently positive.")
    else:
        print(f"\n    >>> VERDICT: UNCERTAIN. Mixed signals.")

    # ═══════════════════════════════════════════════════════════
    # PART 3: WHY DOES REAL TEST SHOW STRONGER SIGNAL?
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"  PART 3: WHY DOES REAL TEST SHOW STRONGER INTERACTION?")
    print(f"{'='*70}")

    # --- 3a. R^2_add comparison ---
    print(f"\n  3a. R^2_additive comparison (RF-500):")

    # Holdout setup
    rf_ho_add = RandomForestRegressor(
        n_estimators=500, random_state=0, n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF)
    rf_ho_add.fit(X_add_tr_ho, y_ho_train)
    r2a_ho = true_r2(y_ho_test, rf_ho_add.predict(X_add_te_ho))

    # Real test setup
    r2a_real = r2a  # already computed above

    print(f"    Train holdout (n_train={nh}, n_test={len(ho_test_cpx)}): R^2_add = {r2a_ho:.4f}")
    print(f"    Real test    (n_train={nr}, n_test={len(test_cpx)}): R^2_add = {r2a_real:.4f}")
    print(f"    Difference: {r2a_ho - r2a_real:+.4f} (holdout higher by {r2a_ho - r2a_real:+.4f})")

    # --- 3b. Label variance comparison ---
    print(f"\n  3b. Label statistics comparison:")
    print(f"    Holdout train: mean={y_ho_train.mean():.3f}, std={y_ho_train.std():.3f}")
    print(f"    Holdout test:  mean={y_ho_test.mean():.3f}, std={y_ho_test.std():.3f}")
    print(f"    Real train:    mean={y_train.mean():.3f}, std={y_train.std():.3f}")
    print(f"    Real test:     mean={y_test.mean():.3f}, std={y_test.std():.3f}")

    # --- 3c. Cross-contact residual variance comparison ---
    print(f"\n  3c. Cross-contact residual variance (after regressing on X_add):")
    from sklearn.linear_model import LinearRegression
    # Holdout
    XC_resid_ho_te = np.zeros_like(XC_ho[nh:])
    for j in range(81):
        lr = LinearRegression().fit(X_add_tr_ho, XC_ho[:nh, j])
        XC_resid_ho_te[:, j] = XC_ho[nh:, j] - lr.predict(X_add_te_ho)
    var_resid_ho = np.mean(np.var(XC_resid_ho_te, axis=0))

    # Real test
    XC_resid_real_te = np.zeros_like(XC_real[nr:])
    for j in range(81):
        lr = LinearRegression().fit(X_add_tr_real, XC_real[:nr, j])
        XC_resid_real_te[:, j] = XC_real[nr:, j] - lr.predict(X_add_te_real)
    var_resid_real = np.mean(np.var(XC_resid_real_te, axis=0))

    print(f"    Holdout test:  mean residual variance = {var_resid_ho:.4f}")
    print(f"    Real test:     mean residual variance = {var_resid_real:.4f}")
    print(f"    Ratio (real/holdout): {var_resid_real/var_resid_ho:.4f}")

    # --- 3d. Oracle contradiction diagnosis ---
    print(f"\n  3d. Oracle contradiction diagnosis:")
    print(f"    Real RF-500 Interaction: {interaction:+.4f} (significant: {boot['ci_low'] > 0})")
    print(f"    Oracle at delta=0.12:     +0.001 (from n490_reanalysis)")
    print(f"    Oracle at delta=0.10:     -0.003 (from n490_reanalysis)")
    print(f"")
    print(f"    The oracle direction is a LINEAR combination derived from the")
    print(f"    prediction difference yhat_full - yhat_add on TRAIN data.")
    print(f"    When this direction is injected into labels and RF is refit,")
    print(f"    the recovery is poor (RF can't re-learn this linear direction).")
    print(f"")
    print(f"    The REAL interaction signal may involve:")
    print(f"    (a) Nonlinear feature interactions that RF exploits naturally")
    print(f"    (b) Feature combinations not captured by the linear oracle direction")
    print(f"    (c) Or... the +{interaction:+.4f} is a false positive (overfitting)")
    print(f"")
    print(f"    The overfitting diagnosis (Part 2) is the key adjudicator.")

    # --- 3e. Sequence-identity split effect ---
    print(f"\n  3e. Sequence-identity split effect:")
    print(f"    LBA-30 uses a 30% sequence-identity split. The real test set contains")
    print(f"    complexes whose proteins share <30% sequence identity with training")
    print(f"    proteins. The train-internal holdout is a RANDOM split of the train")
    print(f"    set, so holdout proteins share high sequence identity with training")
    print(f"    proteins.")
    print(f"")
    print(f"    Consequence: on the holdout set, self-contact features can 'memorize'")
    print(f"    through similar proteins → R^2_add is inflated → less room for cross-")
    print(f"    contacts to add value (Interaction suppressed). On the real test set,")
    print(f"    sequence-novel proteins make self-contacts less predictive → R^2_add")
    print(f"    is lower → cross-contacts have more room to contribute → Interaction")
    print(f"    appears larger.")
    print(f"")
    print(f"    This is a REAL phenomenon, not a bug. The sequence-identity split")
    print(f"    correctly penalizes the additive baseline, revealing cross-contact")
    print(f"    contribution that the random holdout hid. HOWEVER, this does not")
    print(f"    prove the Interaction is real — it only explains WHY it's larger.")
    print(f"    The overfitting diagnosis (Part 2) must still be passed.")

    # ═══════════════════════════════════════════════════════════
    # Overall adjudication
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"  OVERALL ADJUDICATION")
    print(f"{'='*70}")

    print(f"""
  BUG SCOPE:
    - Calibration experiments (gates, non-nesting trap):        AFFECTED
    - Power analyses (MDES, estimator ladder v1):               AFFECTED
    - Coupling audit (CCA, r_size):                             MINOR (descriptive)
    - Decoy positive control (AUC 0.998):                       NOT AFFECTED
    - Original benchmark (CNN3D, GNN, etc.):                    NOT AFFECTED

  RF-500 OVERFITTING DIAGNOSIS (real test, n={len(test_cpx)}):
    - Train-test R^2_full gap: {rf_train_test_gap:.4f}
    - CV Interaction:          {rf_cv_mean:+.4f} +/- {rf_cv_std:.4f}
    - Test Interaction:        {interaction:+.4f} [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]
    - Overfitting:             {rf_overfitting}
    - CV > SE:                 {rf_cv_positive}
    - CV stable:               {rf_cv_stable}

  R^2_add COMPARISON:
    - Holdout (random split):  R^2_add = {r2a_ho:.4f}
    - Real test (seq-id split): R^2_add = {r2a_real:.4f}
    - Gap: {r2a_ho - r2a_real:+.4f} (holdout inflates additive baseline by {r2a_ho - r2a_real:+.4f})

  FINAL VERDICT:
""")

    if rf_overfitting and not rf_cv_positive:
        print(f"    +{interaction:+.4f} IS LIKELY OVERFITTING NOISE.")
        print(f"    Despite the real test set being correct, the RF-500 Interaction")
        print(f"    does not survive cross-validation. The significant bootstrap CI")
        print(f"    on the held-out test set is likely a false positive from")
        print(f"    high-capacity RF fitting noise in the 81 extra dimensions.")
        print(f"    The original 'inconclusive' designation STANDS.")
        print(f"    The calibration experiments still need re-verification on real test.")
        final_verdict = "INCONCLUSIVE_STANDS"
    elif rf_overfitting and rf_cv_positive and rf_cv_stable:
        print(f"    MIXED: Overfitting present but CV consistently positive.")
        print(f"    +{interaction:+.4f} may be partially real. The magnitude is uncertain.")
        print(f"    Recommend: report 'weakly detectable (CV ΔR^2={rf_cv_mean:+.4f}+/-{rf_cv_std:.4f})'")
        print(f"    with clear caveats about overfitting.")
        final_verdict = "WEAKLY_DETECTABLE_WITH_CAVEATS"
    elif not rf_overfitting and rf_cv_positive:
        print(f"    +{interaction:+.4f} IS LIKELY REAL.")
        print(f"    The Interaction survives cross-validation with low overfitting.")
        print(f"    The shift from holdout to real test reveals a genuine signal")
        print(f"    that the sequence-identity split correctly exposes.")
        print(f"    Calibration experiments should be re-run on real test to confirm.")
        final_verdict = "LIKELY_REAL"
    else:
        print(f"    UNCERTAIN: Mixed signals. Cannot adjudicate cleanly.")
        print(f"    Recommend: INCONCLUSIVE with detailed diagnostics reported.")
        final_verdict = "UNCERTAIN"

    # ═══════════════════════════════════════════════════════════
    # Save
    # ═══════════════════════════════════════════════════════════

    output = {
        "part1_bug_scope": {
            "affected_calibration": [
                "nested_interaction.py", "positive_control_purity.py",
                "variance_partition.py"
            ],
            "affected_power": [
                "power_analysis_definitive.py", "estimator_ladder.py",
                "power_analysis.py", "power_analysis_v2.py", "power_analysis_v3_rf.py"
            ],
            "affected_descriptive": ["self_contact_coupling_audit.py"],
            "not_affected": [
                "decoy_positive_control.py", "n490_reanalysis.py",
                "run_benchmark.py", "run_cnn3d_verify.py", "run_residual_experiment.py",
                "bootstrap_significance.py", "leakage_probe.py", "tune_gnn.py"
            ],
            "conclusions_requiring_reverification": [
                "Non-nesting trap (Interaction shift -0.095 -> +0.024)",
                "Gate checks (positive +0.020 sig, negative +0.024 ns)",
                "Real LBA Interaction estimate",
                "MDES estimate (0.061)",
                "Estimator ladder (all-ns at n=360)",
            ],
        },
        "part2_rf500_overfitting": {
            "learning_curve": rf_curve,
            "cv": {
                "interactions": [float(x) for x in rf_cv_interactions],
                "r2_add": [float(x) for x in rf_cv_r2a],
                "r2_full": [float(x) for x in rf_cv_r2f],
                "mean": rf_cv_mean, "std": rf_cv_std, "se": rf_cv_se,
            },
            "full_evaluation": {
                "r2_add": float(r2a), "r2_full": float(r2f),
                "interaction": float(interaction),
                "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
                "significant": boot["ci_low"] > 0,
            },
            "rf100_comparison": {
                "interaction": boot100["obs"],
                "ci_low": boot100["ci_low"], "ci_high": boot100["ci_high"],
                "significant": boot100["ci_low"] > 0,
            },
            "train_test_gap": float(rf_train_test_gap),
            "overfitting_detected": rf_overfitting,
            "cv_positive": rf_cv_positive,
            "cv_stable": rf_cv_stable,
        },
        "part3_why_stronger": {
            "r2_add_holdout": float(r2a_ho),
            "r2_add_real_test": float(r2a_real),
            "r2_add_gap": float(r2a_ho - r2a_real),
            "label_std_holdout_test": float(y_ho_test.std()),
            "label_std_real_test": float(y_test.std()),
            "cross_resid_var_holdout": float(var_resid_ho),
            "cross_resid_var_real": float(var_resid_real),
            "sequence_identity_effect": (
                "Real test uses 30% seq-id split -> novel proteins -> "
                "self-contacts less predictive -> R^2_add lower -> more "
                "room for cross-contact contribution. Holdout uses random "
                "split -> similar proteins in train/test -> R^2_add inflated "
                "-> Interaction suppressed."
            ),
            "oracle_contradiction": (
                "Oracle direction is linear approximation of RF prediction "
                "delta. RF cannot re-learn this direction from features when "
                "injected synthetically (recovery << 1). Real interaction may "
                "involve nonlinear patterns RF exploits naturally, OR the "
                "+0.044 may be a false positive. Overfitting diagnosis (Part 2) "
                "adjudicates."
            ),
        },
        "final_verdict": final_verdict,
    }

    json_path = OUT_DIR / "pipeline_bug_audit.json"
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved: {json_path}")

    # CSV summary
    csv_path = OUT_DIR / "audit_summary.csv"
    with open(csv_path, "w") as f:
        f.write("section,metric,value\n")
        f.write(f"bug_scope,affected_calibration,True\n")
        f.write(f"bug_scope,affected_power,True\n")
        f.write(f"bug_scope,decoy_not_affected,True\n")
        f.write(f"rf500_cv,cv_mean,{rf_cv_mean:.6f}\n")
        f.write(f"rf500_cv,cv_std,{rf_cv_std:.6f}\n")
        f.write(f"rf500_cv,cv_se,{rf_cv_se:.6f}\n")
        f.write(f"rf500_cv,overfitting,{rf_overfitting}\n")
        f.write(f"rf500_cv,cv_positive,{rf_cv_positive}\n")
        f.write(f"rf500_full,interaction,{interaction:.6f}\n")
        f.write(f"rf500_full,ci_low,{boot['ci_low']:.6f}\n")
        f.write(f"rf500_full,ci_high,{boot['ci_high']:.6f}\n")
        f.write(f"rf500_full,significant,{boot['ci_low'] > 0}\n")
        f.write(f"r2_add,holdout,{r2a_ho:.6f}\n")
        f.write(f"r2_add,real_test,{r2a_real:.6f}\n")
        f.write(f"r2_add,gap,{r2a_ho - r2a_real:.6f}\n")
        f.write(f"final,verdict,{final_verdict}\n")
    print(f"Saved: {csv_path}")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
