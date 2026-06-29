"""
permutation_floor_audit.py -- Permutation Test for Negative Control Floor
===========================================================================

ADJUDICATES between two competing explanations for the negative control
Interaction floor (+0.018, CI [+0.004, +0.034]):

  H1 (Feature-abundance): RF benefits from 81 extra dimensions regardless
      of their content. The floor persists even when cross-contact features
      are randomly permuted (destroying any coupling with self/labels).

  H2 (Cross/self coupling): Cross-contact features carry noisy copies of
      self-contact information through holo-structure coupling (CCA~0.60).
      When cross features are permuted, this coupling is destroyed and
      the Interaction drops to ~0.

EXPERIMENT:
  1. Baseline: reproduce ΔR² = +0.018 on negative control with real data.
  2. Permutation (N=100): permute the 81 cross-contact feature columns
     across samples (independently for train and test). Keep self-contact
     features and labels unchanged. Re-fit models, compute ΔR².
  3. Compare observed ΔR² against permutation null distribution.
  4. Multi-seed check: repeat with 5 different negative control label seeds.

RED LINES:
  - Report honestly. If permutation proves the floor comes from coupling,
    the "feature-abundance" explanation was wrong. Accept the correction.
  - Do NOT tune the permutation to produce a desired result.

Output: results/permutation_floor_audit/
"""

import json, sys, time, warnings
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))
from src.data import load_atom3d_split

ELEMENTS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
warnings.filterwarnings("ignore")

OUT_DIR = PROJ / "results" / "permutation_floor_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════

CUTOFF = 12.0
N_ESTIMATORS = 500
RF_RANDOM_STATE = 0
MIN_SAMPLES_LEAF = 5
N_TRAIN = 2500
TRAIN_SEED = 123

N_PERMUTATIONS = 100
PERMUTATION_SEED = 42

# Negative control label seeds (multi-seed check)
NEG_SEEDS = [
    (100, 101, 102),   # original
    (200, 201, 202),   # seed set 2
    (300, 301, 302),   # seed set 3
    (400, 401, 402),   # seed set 4
    (500, 501, 502),   # seed set 5
]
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
    """y = f(L) + g(P) + noise, equal-variance additive components."""
    rng_L = np.random.RandomState(seed_L); rng_P = np.random.RandomState(seed_P)
    w_L = rng_L.randn(45); w_L /= np.linalg.norm(w_L)
    w_P = rng_P.randn(45); w_P /= np.linalg.norm(w_P)
    f_L_raw = X_L @ w_L; g_P_raw = X_P @ w_P
    f_L = f_L_raw / np.std(f_L_raw)
    g_P = g_P_raw / np.std(g_P_raw)
    signal = f_L + g_P
    noise = np.random.RandomState(seed_noise).randn(len(signal))
    noise = noise * noise_ratio * np.std(signal)
    return signal + noise, f_L, g_P

# ═══════════════════════════════════════════════════════════════
# Single evaluation (baseline or permuted)
# ═══════════════════════════════════════════════════════════════

def evaluate_interaction(X_self_tr, X_cross_tr, y_tr, X_self_te, X_cross_te, y_te):
    """Fit RF_add and RF_full, return Interaction = R^2_full - R^2_add."""
    rf_add = RandomForestRegressor(n_estimators=N_ESTIMATORS, random_state=RF_RANDOM_STATE,
                                    n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF)
    rf_full = RandomForestRegressor(n_estimators=N_ESTIMATORS, random_state=RF_RANDOM_STATE,
                                     n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF)

    X_full_tr = np.column_stack([X_self_tr, X_cross_tr])
    X_full_te = np.column_stack([X_self_te, X_cross_te])

    rf_add.fit(X_self_tr, y_tr)
    rf_full.fit(X_full_tr, y_tr)

    r2_add = true_r2(y_te, rf_add.predict(X_self_te))
    r2_full = true_r2(y_te, rf_full.predict(X_full_te))
    return r2_full - r2_add, r2_add, r2_full

# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--lba-dir", type=str, default="data/lba")
    parser.add_argument("--n-permutations", type=int, default=N_PERMUTATIONS)
    args = parser.parse_args()

    P = args.n_permutations
    print("=" * 70)
    print("  PERMUTATION FLOOR AUDIT")
    print(f"  N_perm={P}, neg_label_seeds={len(NEG_SEEDS)}")
    print("=" * 70)

    # ═══════════════════════════════════════════════════════════
    # Load data
    # ═══════════════════════════════════════════════════════════
    print(f"\n[1/5] Loading data...")
    t0 = time.time()
    ds_train = load_atom3d_split(args.lba_dir, "train")
    print(f"  Train: {len(ds_train.complexes)} complexes ({time.time()-t0:.0f}s)")
    t1 = time.time()
    ds_test = load_atom3d_split(args.lba_dir, "test")
    print(f"  Test:  {len(ds_test.complexes)} complexes ({time.time()-t1:.0f}s)")

    rng_tr = np.random.RandomState(TRAIN_SEED)
    tr_idx = rng_tr.choice(len(ds_train.complexes), size=N_TRAIN, replace=False)
    train_cpx = [ds_train.complexes[i] for i in tr_idx]
    test_cpx = ds_test.complexes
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
    print(f"  {X_L_all.shape[1]}+{X_P_all.shape[1]}+{X_cross_all.shape[1]} dims, "
          f"{len(all_cpx)} complexes ({time.time()-t0:.0f}s)")

    X_self_all = np.column_stack([X_L_all, X_P_all])
    X_L_tr = X_L_all[:n_train]; X_L_te = X_L_all[n_train:]
    X_P_tr = X_P_all[:n_train]; X_P_te = X_P_all[n_train:]
    X_self_tr = X_self_all[:n_train]; X_self_te = X_self_all[n_train:]
    X_cross_tr = X_cross_all[:n_train]; X_cross_te = X_cross_all[n_train:]

    # ═══════════════════════════════════════════════════════════
    # 1. BASELINE: Reproduce ΔR² = +0.018 across multiple seeds
    # ═══════════════════════════════════════════════════════════
    print(f"\n[3/5] BASELINE: Negative control across {len(NEG_SEEDS)} seeds...")
    print(f"  {'Seed set':<12s} {'R^2_add':>8s} {'R^2_full':>8s} {'Interaction':>12s}")
    print(f"  {'-'*42}")

    baseline_results = []
    for seed_set in NEG_SEEDS:
        sL, sP, sN = seed_set
        y_neg_tr, _, _ = generate_negative_labels(X_L_tr, X_P_tr, sL, sP, sN, NOISE_RATIO)
        y_neg_te, _, _ = generate_negative_labels(X_L_te, X_P_te, sL, sP, sN + 1000, NOISE_RATIO)

        interaction, r2a, r2f = evaluate_interaction(
            X_self_tr, X_cross_tr, y_neg_tr, X_self_te, X_cross_te, y_neg_te)
        baseline_results.append({"seed_set": seed_set, "interaction": interaction,
                                  "r2_add": r2a, "r2_full": r2f})

        marker = " <-- original" if seed_set == NEG_SEEDS[0] else ""
        print(f"  ({sL},{sP},{sN})   {r2a:>8.4f} {r2f:>8.4f} {interaction:>+12.4f}{marker}")

    baseline_interactions = [r["interaction"] for r in baseline_results]
    baseline_mean = np.mean(baseline_interactions)
    baseline_std = np.std(baseline_interactions)
    print(f"\n  Cross-seed: mean={baseline_mean:+.4f}, std={baseline_std:.4f}, "
          f"range=[{min(baseline_interactions):+.4f}, {max(baseline_interactions):+.4f}]")

    # ═══════════════════════════════════════════════════════════
    # 2. PERMUTATION TEST
    # ═══════════════════════════════════════════════════════════
    print(f"\n[4/5] PERMUTATION TEST: {P} permutations of cross-contact features...")
    print(f"  Procedure:")
    print(f"    1. Generate negative control labels (original seed)")
    print(f"    2. For each perm k in 1..{P}:")
    print(f"       a. Independently permute train cross rows and test cross rows")
    print(f"       b. Keep X_self and labels unchanged")
    print(f"       c. Fit RF_add(X_self), RF_full([X_self | X_cross_permuted])")
    print(f"       d. Compute Interaction = R^2_full - R^2_add on test")
    print(f"    3. Distribution of Interaction under H0: no coupling between")
    print(f"       cross-contact features and labels/self-features")

    # Use the original seed for labels
    sL0, sP0, sN0 = NEG_SEEDS[0]
    y_neg_tr, _, _ = generate_negative_labels(X_L_tr, X_P_tr, sL0, sP0, sN0, NOISE_RATIO)
    y_neg_te, _, _ = generate_negative_labels(X_L_te, X_P_te, sL0, sP0, sN0 + 1000, NOISE_RATIO)

    perm_interactions = np.zeros(P)
    perm_r2a = np.zeros(P)
    perm_r2f = np.zeros(P)
    perm_rng = np.random.RandomState(PERMUTATION_SEED)

    for k in range(P):
        # Independent permutations for train and test cross-contact features
        perm_tr = perm_rng.permutation(n_train)
        perm_te = perm_rng.permutation(n_test)

        X_cross_tr_perm = X_cross_tr[perm_tr]
        X_cross_te_perm = X_cross_te[perm_te]

        interaction, r2a, r2f = evaluate_interaction(
            X_self_tr, X_cross_tr_perm, y_neg_tr,
            X_self_te, X_cross_te_perm, y_neg_te)

        perm_interactions[k] = interaction
        perm_r2a[k] = r2a
        perm_r2f[k] = r2f

        if (k + 1) % 20 == 0:
            running_mean = np.mean(perm_interactions[:k+1])
            print(f"    perm {k+1:3d}/{P}: running mean Interaction = {running_mean:+.4f}")

    perm_mean = np.mean(perm_interactions)
    perm_std = np.std(perm_interactions)
    perm_ci = np.percentile(perm_interactions, [2.5, 97.5])

    # Permutation p-value: P(perm >= obs) under H0
    obs_interaction = baseline_results[0]["interaction"]
    perm_p_upper = np.mean(perm_interactions >= obs_interaction)
    perm_p_two = 2 * min(perm_p_upper, 1 - perm_p_upper)

    print(f"\n  Permutation distribution (N={P}):")
    print(f"    Mean:       {perm_mean:+.4f}")
    print(f"    Std:        {perm_std:.4f}")
    print(f"    95% CI:     [{perm_ci[0]:+.4f}, {perm_ci[1]:+.4f}]")
    print(f"    Observed:   {obs_interaction:+.4f}")
    print(f"    P(perm >= obs) = {perm_p_upper:.4f}")
    print(f"    Permutation two-sided p = {perm_p_two:.4f}")

    # ═══════════════════════════════════════════════════════════
    # 3. ADJUDICATION
    # ═══════════════════════════════════════════════════════════
    print(f"\n[5/5] ADJUDICATION")
    print(f"{'='*70}")

    # H1 (feature-abundance): permuted ΔR² ≈ baseline ΔR²
    # H2 (cross/self coupling): permuted ΔR² ≈ 0 (or significantly lower)

    delta_from_zero = abs(perm_mean)
    delta_from_obs = abs(perm_mean - obs_interaction)
    perm_ci_includes_zero = perm_ci[0] <= 0 <= perm_ci[1]
    obs_above_perm_ci = obs_interaction > perm_ci[1]

    print(f"\n  Permutation mean:    {perm_mean:+.4f}")
    print(f"  Observed (baseline): {obs_interaction:+.4f}")
    print(f"  Difference:          {obs_interaction - perm_mean:+.4f}")
    print(f"  Perm 95% CI:         [{perm_ci[0]:+.4f}, {perm_ci[1]:+.4f}]")
    print(f"  Perm CI includes 0:  {perm_ci_includes_zero}")
    print(f"  Obs > perm 97.5%:    {obs_above_perm_ci}")

    if perm_ci_includes_zero and obs_above_perm_ci:
        print(f"\n  >>> VERDICT: CROSS/SELF COUPLING (H2) is the dominant cause.")
        print(f"  >>> The permutation distribution centers near zero ({perm_mean:+.4f}),")
        print(f"  >>> indicating that when cross-self coupling is destroyed, the")
        print(f"  >>> Interaction floor VANISHES. The observed +{obs_interaction:+.4f}")
        print(f"  >>> lies ABOVE the permutation 97.5% CI ({perm_ci[1]:+.4f}).")
        print(f"  >>>")
        print(f"  >>> The 'feature-abundance' hypothesis (H1) is REFUTED:")
        print(f"  >>> 81 extra dimensions alone do NOT produce the +0.018 floor.")
        print(f"  >>> The floor comes from cross-contact features carrying noisy")
        print(f"  >>> copies of self-contact information through holo coupling.")
        print(f"  >>>")
        print(f"  >>> CORRECTION TO PAPER: The negative control does NOT measure")
        print(f"  >>> a 'feature-abundance bias.' It measures real predictive power")
        print(f"  >>> of cross-contact features for self-generated labels, mediated")
        print(f"  >>> by CCA~0.60 coupling. The floor is a coupling artifact, not an")
        print(f"  >>> estimator artifact.")
        verdict = "H2_COUPLING"
    elif not perm_ci_includes_zero and abs(perm_mean - obs_interaction) < 0.01:
        print(f"\n  >>> VERDICT: FEATURE-ABUNDANCE (H1) is the dominant cause.")
        print(f"  >>> The permutation distribution mean ({perm_mean:+.4f}) is near")
        print(f"  >>> the observed value ({obs_interaction:+.4f}), indicating that")
        print(f"  >>> destroying cross-self coupling does NOT eliminate the floor.")
        print(f"  >>> The extra 81 dimensions provide a genuine estimator benefit.")
        print(f"  >>>")
        print(f"  >>> The 'feature-abundance' hypothesis is SUPPORTED.")
        verdict = "H1_FEATURE_ABUNDANCE"
    elif perm_ci_includes_zero and abs(obs_interaction - perm_mean) < 0.01:
        print(f"\n  >>> VERDICT: INCONCLUSIVE. Both permuted and observed are near zero.")
        print(f"  >>> The floor is barely above noise and the permutation doesn't")
        print(f"  >>> clearly separate the two hypotheses.")
        verdict = "INCONCLUSIVE_NEAR_ZERO"
    else:
        print(f"\n  >>> VERDICT: MIXED. See detailed numbers above.")
        print(f"  >>> Permutation mean = {perm_mean:+.4f}, observed = {obs_interaction:+.4f}")
        verdict = "MIXED"

    # Multi-seed stability
    print(f"\n  Multi-seed stability check ({len(NEG_SEEDS)} seeds):")
    print(f"    Mean Interaction: {baseline_mean:+.4f} +/- {baseline_std:.4f}")
    print(f"    Range: [{min(baseline_interactions):+.4f}, {max(baseline_interactions):+.4f}]")
    if baseline_std < 0.01:
        print(f"    >>> Stable across seeds. Floor is NOT a single-seed artifact.")
    else:
        print(f"    >>> Some seed variability. Floor magnitude depends on f/g projection.")

    # ═══════════════════════════════════════════════════════════
    # Save
    # ═══════════════════════════════════════════════════════════

    output = {
        "config": {
            "n_train": n_train, "n_test": n_test,
            "n_permutations": P, "permutation_seed": PERMUTATION_SEED,
            "neg_label_seeds": [list(s) for s in NEG_SEEDS],
            "noise_ratio": NOISE_RATIO,
            "rf_trees": N_ESTIMATORS, "rf_min_samples_leaf": MIN_SAMPLES_LEAF,
            "permutation_procedure": (
                "For each permutation k: independently shuffle row order of "
                "81 cross-contact features for train and test. Keep X_self and "
                "labels unchanged. Re-fit RF_add and RF_full, compute Interaction. "
                "This destroys cross-self coupling while preserving marginal "
                "distributions and feature dimensionality."
            ),
        },
        "baseline": {
            "per_seed": [{str(s): r} for s, r in zip(NEG_SEEDS, baseline_results)],
            "interactions": [float(x) for x in baseline_interactions],
            "mean": float(baseline_mean),
            "std": float(baseline_std),
        },
        "permutation": {
            "interactions": [float(x) for x in perm_interactions],
            "r2_add": [float(x) for x in perm_r2a],
            "r2_full": [float(x) for x in perm_r2f],
            "mean": float(perm_mean),
            "std": float(perm_std),
            "ci_2_5": float(perm_ci[0]),
            "ci_97_5": float(perm_ci[1]),
            "p_upper": float(perm_p_upper),
            "p_two_sided": float(perm_p_two),
        },
        "verdict": verdict,
        "interpretation": {
            "H1_feature_abundance": "Extra dimensions benefit RF regardless of content. Permuted ΔR² ≈ observed ΔR².",
            "H2_cross_self_coupling": "Cross features carry self info through holo coupling. Permuting destroys this; ΔR² → 0.",
            "evidence_for": "H2" if verdict == "H2_COUPLING" else ("H1" if verdict == "H1_FEATURE_ABUNDANCE" else "mixed"),
        },
    }

    json_path = OUT_DIR / "permutation_floor_audit.json"
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nSaved: {json_path}")

    csv_path = OUT_DIR / "permutation_results.csv"
    with open(csv_path, "w") as f:
        f.write("type,seed_set,interaction,r2_add,r2_full\n")
        for i, r in enumerate(baseline_results):
            f.write(f"baseline,{NEG_SEEDS[i]},{r['interaction']:.6f},{r['r2_add']:.6f},{r['r2_full']:.6f}\n")
        for k in range(P):
            f.write(f"permutation,{k},{perm_interactions[k]:.6f},{perm_r2a[k]:.6f},{perm_r2f[k]:.6f}\n")
        f.write(f"summary,perm_mean,,{perm_mean:.6f},,\n")
        f.write(f"summary,perm_ci_low,,{perm_ci[0]:.6f},,\n")
        f.write(f"summary,perm_ci_high,,{perm_ci[1]:.6f},,\n")
        f.write(f"summary,baseline_mean,,{baseline_mean:.6f},,\n")
        f.write(f"summary,verdict,,{verdict},,\n")
    print(f"Saved: {csv_path}")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
