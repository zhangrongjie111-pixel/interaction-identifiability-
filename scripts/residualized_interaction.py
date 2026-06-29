"""
residualized_interaction.py -- Residualized Cross-Contact Interaction
=======================================================================

TESTS whether the real LBA Interaction (+0.044) contains any increment
BEYOND the linear self-contact shadow carried by cross-contact features
through holo-structure coupling (CCA~0.60).

DESIGN:
  1. Residualize X_cross (81d) on X_self (90d) using OLS fitted on TRAIN ONLY.
  2. Apply same coefficients to transform TRAIN and TEST cross features.
  3. Construct full_resid = [X_self(90d) | X_cross_resid(81d)] = 171d (nested).
  4. Compute Delta-R^2_resid = R^2_full_resid - R^2_additive.
  5. Compare against original Delta-R^2 (+0.044).

VALIDATION: Same procedure on negative control. The coupling baseline
(+0.013) should shrink dramatically after residualization, confirming
the method strips linear self-contact information from cross features.

RED LINES:
  - Residualization coefficients fit on TRAIN ONLY, applied to both.
  - Only strips LINEAR coupling; nonlinear coupling may remain.
  - Cannot claim surviving increment = "physical interaction."
  - Report honestly regardless of direction.

Output: results/residualized_interaction/
"""

import json, sys, time, warnings
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))
from src.data import load_atom3d_split

ELEMENTS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
warnings.filterwarnings("ignore")

OUT_DIR = PROJ / "results" / "residualized_interaction"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════

CUTOFF = 12.0
N_ESTIMATORS = 500
RF_RANDOM_STATE = 0
MIN_SAMPLES_LEAF = 5
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 42

N_TRAIN = 2500
TRAIN_SEED = 123

# Negative control seeds
NEG_SEED_L = 100; NEG_SEED_P = 101; NEG_SEED_NOISE = 102
NOISE_RATIO = 0.30

# ═══════════════════════════════════════════════════════════════
# Metrics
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
            "se": float(np.std(reps)), "r2_full": float(true_r2(y_test, yhat_full)),
            "r2_additive": float(true_r2(y_test, yhat_add))}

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
# Label generation
# ═══════════════════════════════════════════════════════════════

def generate_negative_labels(X_L, X_P, seed_L, seed_P, seed_noise, noise_ratio=0.30):
    rng_L = np.random.RandomState(seed_L); rng_P = np.random.RandomState(seed_P)
    w_L = rng_L.randn(45); w_L /= np.linalg.norm(w_L)
    w_P = rng_P.randn(45); w_P /= np.linalg.norm(w_P)
    f_L_raw = X_L @ w_L; g_P_raw = X_P @ w_P
    f_L = f_L_raw / np.std(f_L_raw)
    g_P = g_P_raw / np.std(g_P_raw)
    signal = f_L + g_P
    noise = np.random.RandomState(seed_noise).randn(len(signal))
    noise = noise * noise_ratio * np.std(signal)
    return signal + noise

# ═══════════════════════════════════════════════════════════════
# Residualization (TRAIN ONLY fit, apply to both)
# ═══════════════════════════════════════════════════════════════

def residualize_cross_on_self(X_cross_train, X_self_train, X_cross_apply, X_self_apply):
    """Fit OLS: X_cross[:,j] ~ X_self for each j on TRAIN data only.
    Apply to any dataset (train or test) using the same coefficients.
    Returns X_cross_resid and per-dimension R^2 of the regression.
    """
    n_dims = X_cross_train.shape[1]
    betas = []
    r2_per_dim = np.zeros(n_dims)

    for j in range(n_dims):
        lr = LinearRegression()
        lr.fit(X_self_train, X_cross_train[:, j])
        betas.append((lr.coef_.copy(), lr.intercept_))
        yhat = lr.predict(X_self_train)
        ss_res = np.sum((X_cross_train[:, j] - yhat) ** 2)
        ss_tot = np.sum((X_cross_train[:, j] - np.mean(X_cross_train[:, j])) ** 2)
        r2_per_dim[j] = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Apply to target dataset
    X_resid = np.zeros((len(X_cross_apply), n_dims))
    for j, (coef, intercept) in enumerate(betas):
        X_resid[:, j] = X_cross_apply[:, j] - (X_self_apply @ coef + intercept)

    return X_resid, r2_per_dim

# ═══════════════════════════════════════════════════════════════
# Evaluate one configuration
# ═══════════════════════════════════════════════════════════════

def evaluate_setup(name, X_self_tr, X_cross_tr, y_tr, X_self_te, X_cross_te, y_te,
                   rf_state=RF_RANDOM_STATE, n_boot=N_BOOTSTRAP, boot_seed=BOOTSTRAP_SEED):
    """Fit RF_add and RF_full, compute Interaction with bootstrap CI."""
    X_full_tr = np.column_stack([X_self_tr, X_cross_tr])
    X_full_te = np.column_stack([X_self_te, X_cross_te])

    rf_add = RandomForestRegressor(n_estimators=N_ESTIMATORS, random_state=rf_state,
                                    n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF)
    rf_full = RandomForestRegressor(n_estimators=N_ESTIMATORS, random_state=rf_state,
                                     n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF)

    rf_add.fit(X_self_tr, y_tr)
    rf_full.fit(X_full_tr, y_tr)

    yhat_add = rf_add.predict(X_self_te)
    yhat_full = rf_full.predict(X_full_te)

    boot = bootstrap_interaction_ci(y_te, yhat_full, yhat_add, n_boot, boot_seed)

    print(f"  {name}: R^2_add={boot['r2_additive']:.4f}, R^2_full={boot['r2_full']:.4f}, "
          f"Int={boot['obs']:+.4f} [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}] "
          f"{'sig' if boot['ci_low'] > 0 else 'ns'}")

    return boot

# Also evaluate with RF-100
def evaluate_rf100(X_self_tr, X_cross_tr, y_tr, X_self_te, X_cross_te, y_te):
    X_full_tr = np.column_stack([X_self_tr, X_cross_tr])
    X_full_te = np.column_stack([X_self_te, X_cross_te])

    rf_add = RandomForestRegressor(n_estimators=100, random_state=RF_RANDOM_STATE,
                                    n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF)
    rf_full = RandomForestRegressor(n_estimators=100, random_state=RF_RANDOM_STATE,
                                     n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF)

    rf_add.fit(X_self_tr, y_tr)
    rf_full.fit(X_full_tr, y_tr)

    boot = bootstrap_interaction_ci(y_te, rf_full.predict(X_full_te),
                                     rf_add.predict(X_self_te), N_BOOTSTRAP, BOOTSTRAP_SEED)
    return boot

# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--lba-dir", type=str, default="data/lba")
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    args = parser.parse_args()

    print("=" * 70)
    print("  RESIDUALIZED INTERACTION: Does increment survive")
    print("  linear self-contact decoupling?")
    print("=" * 70)

    # ═══════════════════════════════════════════════════════════
    # Load data
    # ═══════════════════════════════════════════════════════════
    print(f"\n[1/5] Loading data...")
    t0 = time.time()
    ds_train = load_atom3d_split(args.lba_dir, "train")
    print(f"  Train: {len(ds_train.complexes)} ({time.time()-t0:.0f}s)")
    t1 = time.time()
    ds_test = load_atom3d_split(args.lba_dir, "test")
    print(f"  Test:  {len(ds_test.complexes)} ({time.time()-t1:.0f}s)")

    rng_tr = np.random.RandomState(TRAIN_SEED)
    tr_idx = rng_tr.choice(len(ds_train.complexes), size=args.n_train, replace=False)
    train_cpx = [ds_train.complexes[i] for i in tr_idx]
    test_cpx = ds_test.complexes
    y_train_real = np.array([ds_train.labels[i] for i in tr_idx], dtype=float)
    y_test_real = ds_test.labels
    n_train = len(train_cpx); n_test = len(test_cpx)
    print(f"  n_train={n_train}, n_test={n_test}")

    # ═══════════════════════════════════════════════════════════
    # Extract features
    # ═══════════════════════════════════════════════════════════
    print(f"\n[2/5] Extracting features...")
    all_cpx = train_cpx + test_cpx
    t0 = time.time()
    X_L_all = extract_self_contact_features(all_cpx, side="ligand")
    X_P_all = extract_self_contact_features(all_cpx, side="protein")
    X_cross_all = extract_cross_contact_features(all_cpx)
    print(f"  {len(all_cpx)} complexes ({time.time()-t0:.0f}s)")

    X_self_all = np.column_stack([X_L_all, X_P_all])
    X_self_tr = X_self_all[:n_train]; X_self_te = X_self_all[n_train:]
    X_cross_tr = X_cross_all[:n_train]; X_cross_te = X_cross_all[n_train:]
    X_L_tr = X_L_all[:n_train]; X_L_te = X_L_all[n_train:]
    X_P_tr = X_P_all[:n_train]; X_P_te = X_P_all[n_train:]

    # ═══════════════════════════════════════════════════════════
    # RESIDUALIZATION (TRAIN ONLY)
    # ═══════════════════════════════════════════════════════════
    print(f"\n[3/5] RESIDUALIZATION (TRAIN-ONLY fit):")
    print(f"  FIT:   OLS X_cross_train[:,j] ~ X_self_train for j=1..81")
    print(f"         ({n_train} train samples, {X_self_tr.shape[1]} self dims)")
    print(f"  APPLY: Same coefficients -> X_cross_resid_train")
    print(f"         Same coefficients -> X_cross_resid_test  ({n_test} test samples)")
    print(f"  LEAKAGE CHECK: test never seen during coefficient fitting.")

    # Fit on train, apply to both
    X_cross_resid_tr, r2_resid_train = residualize_cross_on_self(
        X_cross_tr, X_self_tr, X_cross_tr, X_self_tr)
    X_cross_resid_te, _ = residualize_cross_on_self(
        X_cross_tr, X_self_tr, X_cross_te, X_self_te)

    print(f"  Residualization R^2 (train):")
    print(f"    mean={r2_resid_train.mean():.4f}, median={np.median(r2_resid_train):.4f}")
    print(f"    min={r2_resid_train.min():.4f}, max={r2_resid_train.max():.4f}")
    print(f"    fraction R^2 > 0.5: {np.mean(r2_resid_train > 0.5):.3f}")

    # Verify orthogonality on train
    max_corr_train = max(abs(pearsonr(X_cross_resid_tr[:, j], X_self_tr[:, k]))
                         for j in range(81) for k in range(90))
    print(f"  max |corr(X_cross_resid, X_self)| on train: {max_corr_train:.6f}")
    print(f"  (Should be exactly 0 -- OLS guarantees linear orthogonality)")

    # ═══════════════════════════════════════════════════════════
    # REAL LBA: Original vs Residualized
    # ═══════════════════════════════════════════════════════════
    print(f"\n[4/5] REAL LBA INTERACTION: Original vs Residualized")

    # --- Original (unresidualized) ---
    print(f"\n  --- Original cross features ---")
    orig_real = evaluate_setup("RF-500 original", X_self_tr, X_cross_tr, y_train_real,
                                X_self_te, X_cross_te, y_test_real)
    orig_real_rf100 = evaluate_rf100(X_self_tr, X_cross_tr, y_train_real,
                                      X_self_te, X_cross_te, y_test_real)
    print(f"  RF-100 original: Int={orig_real_rf100['obs']:+.4f} "
          f"[{orig_real_rf100['ci_low']:+.4f}, {orig_real_rf100['ci_high']:+.4f}] "
          f"{'sig' if orig_real_rf100['ci_low'] > 0 else 'ns'}")

    # --- Residualized ---
    print(f"\n  --- Residualized cross features ---")
    resid_real = evaluate_setup("RF-500 residualized", X_self_tr, X_cross_resid_tr, y_train_real,
                                 X_self_te, X_cross_resid_te, y_test_real)
    resid_real_rf100 = evaluate_rf100(X_self_tr, X_cross_resid_tr, y_train_real,
                                       X_self_te, X_cross_resid_te, y_test_real)
    print(f"  RF-100 residualized: Int={resid_real_rf100['obs']:+.4f} "
          f"[{resid_real_rf100['ci_low']:+.4f}, {resid_real_rf100['ci_high']:+.4f}] "
          f"{'sig' if resid_real_rf100['ci_low'] > 0 else 'ns'}")

    delta_original = orig_real["obs"]
    delta_resid = resid_real["obs"]
    drop = delta_original - delta_resid
    drop_pct = drop / delta_original * 100 if delta_original > 0 else 0

    print(f"\n  --- Comparison ---")
    print(f"  Original Interaction:     {delta_original:+.4f} [{orig_real['ci_low']:+.4f}, {orig_real['ci_high']:+.4f}]")
    print(f"  Residualized Interaction: {delta_resid:+.4f} [{resid_real['ci_low']:+.4f}, {resid_real['ci_high']:+.4f}]")
    print(f"  Drop:                     {drop:+.4f} ({drop_pct:.0f}% of original)")
    print(f"  Residualized CI crosses 0: {resid_real['ci_low'] <= 0 <= resid_real['ci_high']}")

    # ═══════════════════════════════════════════════════════════
    # NEGATIVE CONTROL: Original vs Residualized (validation)
    # ═══════════════════════════════════════════════════════════
    print(f"\n[5/5] NEGATIVE CONTROL (validation): Original vs Residualized")

    y_neg_tr = generate_negative_labels(X_L_tr, X_P_tr, NEG_SEED_L, NEG_SEED_P,
                                         NEG_SEED_NOISE, NOISE_RATIO)
    y_neg_te = generate_negative_labels(X_L_te, X_P_te, NEG_SEED_L, NEG_SEED_P,
                                         NEG_SEED_NOISE + 1000, NOISE_RATIO)

    # Original
    orig_neg = evaluate_setup("RF-500 original (neg)", X_self_tr, X_cross_tr, y_neg_tr,
                               X_self_te, X_cross_te, y_neg_te)

    # Residualized
    resid_neg = evaluate_setup("RF-500 residualized (neg)", X_self_tr, X_cross_resid_tr, y_neg_tr,
                                X_self_te, X_cross_resid_te, y_neg_te)

    print(f"\n  Negative control comparison:")
    print(f"  Original Interaction:     {orig_neg['obs']:+.4f} [{orig_neg['ci_low']:+.4f}, {orig_neg['ci_high']:+.4f}]")
    print(f"  Residualized Interaction: {resid_neg['obs']:+.4f} [{resid_neg['ci_low']:+.4f}, {resid_neg['ci_high']:+.4f}]")
    neg_drop = orig_neg["obs"] - resid_neg["obs"]
    print(f"  Drop:                     {neg_drop:+.4f}")

    if resid_neg["obs"] < 0.005 and orig_neg["obs"] > 0.01:
        print(f"  >>> Residualization SUCCESSFULLY strips coupling baseline.")
        print(f"  >>> Negative control floor drops from {orig_neg['obs']:+.4f} to {resid_neg['obs']:+.4f}")
    else:
        print(f"  >>> Residualization effect on negative control: {neg_drop:+.4f}")

    # ═══════════════════════════════════════════════════════════
    # ADJUDICATION
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"  ADJUDICATION")
    print(f"{'='*70}")

    resid_sig = resid_real["ci_low"] > 0
    resid_near_zero = abs(resid_real["obs"]) < 0.01

    print(f"\n  Real LBA (original):    {delta_original:+.4f} [{orig_real['ci_low']:+.4f}, {orig_real['ci_high']:+.4f}] "
          f"{'sig' if orig_real['ci_low'] > 0 else 'ns'}")
    print(f"  Real LBA (residualized):{delta_resid:+.4f} [{resid_real['ci_low']:+.4f}, {resid_real['ci_high']:+.4f}] "
          f"{'sig' if resid_sig else 'ns'}")
    print(f"  Drop: {drop:+.4f} ({drop_pct:.0f}% of original)")
    print(f"  RF-100 original:        {orig_real_rf100['obs']:+.4f} "
          f"[{orig_real_rf100['ci_low']:+.4f}, {orig_real_rf100['ci_high']:+.4f}]")
    print(f"  RF-100 residualized:    {resid_real_rf100['obs']:+.4f} "
          f"[{resid_real_rf100['ci_low']:+.4f}, {resid_real_rf100['ci_high']:+.4f}]")
    print(f"\n  Negative control:")
    print(f"    Original:     {orig_neg['obs']:+.4f} [{orig_neg['ci_low']:+.4f}, {orig_neg['ci_high']:+.4f}]")
    print(f"    Residualized: {resid_neg['obs']:+.4f} [{resid_neg['ci_low']:+.4f}, {resid_neg['ci_high']:+.4f}]")

    if resid_sig:
        print(f"\n  >>> RESIDUAL INCREMENT SURVIVES.")
        print(f"  >>> After stripping linear self-contact information from cross")
        print(f"  >>> features, the Interaction remains positive and significant")
        print(f"  >>> (RF-500: {delta_resid:+.4f} [{resid_real['ci_low']:+.4f}, {resid_real['ci_high']:+.4f}]).")
        print(f"  >>> The drop of {drop:+.4f} ({drop_pct:.0f}%) confirms that the linear")
        print(f"  >>> self-contact shadow contributed to the original +{delta_original:.4f}.")
        print(f"  >>>")
        print(f"  >>> RED LINE: The surviving increment cannot be attributed to")
        print(f"  >>> 'physical interaction.' It may reflect nonlinear coupling")
        print(f"  >>> (cross features carrying self info beyond linear) or genuine")
        print(f"  >>> interaction signal. The method only rules out the LINEAR")
        print(f"  >>> self-contact shadow.")
        print(f"  >>>")
        print(f"  >>> PAPER LANGUAGE: 'A small increment (+{delta_resid:+.3f}) survives")
        print(f"  >>> linear decoupling of cross-contact from self-contact features, ")
        print(f"  >>> indicating that cross-contacts carry information beyond the ")
        print(f"  >>> linear self-contact shadow. Whether this reflects nonlinear ")
        print(f"  >>> coupling or genuine protein-ligand interaction cannot be ")
        print(f"  >>> resolved with the current feature representation.'")
        verdict = "SURVIVES_LINEAR_DECOUPLING"
    elif resid_near_zero:
        print(f"\n  >>> INCREMENT CONSISTENT WITH LINEAR SELF-CONTACT SHADOW.")
        print(f"  >>> After residualization, the Interaction drops to {delta_resid:+.4f}")
        print(f"  >>> [{resid_real['ci_low']:+.4f}, {resid_real['ci_high']:+.4f}].")
        print(f"  >>> The original +{delta_original:.4f} is {drop_pct:.0f}% attributable to")
        print(f"  >>> linear self-contact information carried by cross features.")
        print(f"  >>>")
        print(f"  >>> PAPER LANGUAGE: 'The cross-contact increment is consistent")
        print(f"  >>> with a linear self-contact shadow: after regressing cross-contact")
        print(f"  >>> features on self-contact features, the residualized Interaction")
        print(f"  >>> collapses to {delta_resid:+.3f} [{resid_real['ci_low']:+.3f}, {resid_real['ci_high']:+.3f}],")
        print(f"  >>> indicating that cross-contact features contribute no detectable")
        print(f"  >>> incremental variance beyond what is linearly predictable from")
        print(f"  >>> self-contacts alone.'")
        verdict = "CONSISTENT_WITH_LINEAR_SHADOW"
    else:
        print(f"\n  >>> INTERMEDIATE: The residualized Interaction is {delta_resid:+.4f},")
        print(f"  >>> which is neither near-zero nor clearly significant.")
        print(f"  >>> The evidence is inconclusive about whether the increment")
        print(f"  >>> survives linear decoupling.")
        verdict = "INCONCLUSIVE"

    # ═══════════════════════════════════════════════════════════
    # Save
    # ═══════════════════════════════════════════════════════════

    output = {
        "config": {
            "n_train": n_train, "n_test": n_test,
            "train_source": "LBA train, subsample seed=123",
            "test_source": "LBA test via load_atom3d_split(lba_dir, 'test')",
            "rf_trees": N_ESTIMATORS, "rf_min_samples_leaf": MIN_SAMPLES_LEAF,
            "n_bootstrap": N_BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED,
            "residualization": {
                "fit_on": "TRAIN ONLY",
                "applied_to": "TRAIN and TEST (same coefficients)",
                "method": "OLS: X_cross[:,j] ~ X_self for j=1..81",
                "leakage_check": "test never seen during coefficient fitting",
            },
        },
        "real_lba": {
            "original": {k: v for k, v in orig_real.items()},
            "original_rf100": {k: v for k, v in orig_real_rf100.items()},
            "residualized": {k: v for k, v in resid_real.items()},
            "residualized_rf100": {k: v for k, v in resid_real_rf100.items()},
            "drop": float(drop),
            "drop_pct": float(drop_pct),
        },
        "negative_control": {
            "original": {k: v for k, v in orig_neg.items()},
            "residualized": {k: v for k, v in resid_neg.items()},
            "drop": float(neg_drop),
        },
        "residualization_r2": {
            "mean": float(r2_resid_train.mean()),
            "median": float(np.median(r2_resid_train)),
            "min": float(r2_resid_train.min()),
            "max": float(r2_resid_train.max()),
        },
        "verdict": verdict,
    }

    json_path = OUT_DIR / "residualized_interaction.json"
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved: {json_path}")

    csv_path = OUT_DIR / "residualized_summary.csv"
    with open(csv_path, "w") as f:
        f.write("setting,variant,r2_add,r2_full,interaction,ci_low,ci_high\n")
        for setting, orig, resid in [
            ("real", orig_real, resid_real),
            ("real_rf100", orig_real_rf100, resid_real_rf100),
            ("negative", orig_neg, resid_neg),
        ]:
            f.write(f"{setting},original,{orig['r2_additive']:.6f},{orig['r2_full']:.6f},"
                    f"{orig['obs']:.6f},{orig['ci_low']:.6f},{orig['ci_high']:.6f}\n")
            f.write(f"{setting},residualized,{resid['r2_additive']:.6f},{resid['r2_full']:.6f},"
                    f"{resid['obs']:.6f},{resid['ci_low']:.6f},{resid['ci_high']:.6f}\n")
        f.write(f"verdict,{verdict}\n")
    print(f"Saved: {csv_path}")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
