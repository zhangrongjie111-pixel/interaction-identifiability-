"""
decoy_positive_control.py -- Ligand-Permutation Decoy Positive Control
========================================================================

CONSTRUCTION:
  1. Take N real protein-ligand complexes from LBA-30.
  2. Create N "decoy" pairs by permuting ligands across proteins (derangement).
  3. Task: binary classification -- is this pair real (y=1) or decoy (y=0)?
  4. Features: same phi_p (45d), phi_l (45d), phi_pl (81d) as always.

WHY IT WORKS:
  - Each protein appears in BOTH classes (once real, once decoy).
  - Each ligand appears in BOTH classes (once real, once decoy).
  - Single-side models (ProteinOnly, LigandOnly) CANNOT discriminate.
  - Additive features [phi_p, phi_l] CANNOT discriminate (marginals preserved).
  - Only cross-contact features phi_pl carry pairing information.
  - If Full model AUC >> 0.5: interaction IS identifiable in real feature space.
  - If Full model AUC ~ 0.5: interaction signal too weak / feature space insufficient.

GATE CHECKS (all must pass for valid positive control):
  G1: AUC(ProteinOnly) ~ 0.50
  G2: AUC(LigandOnly) ~ 0.50
  G3: AUC(Additive, 90d) ~ 0.50
  G4: AUC(Full, 171d) >> 0.50

Output: results/decoy_positive_control/
"""

import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))
from src.data import load_atom3d_split

ELEMENTS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]

OUT_DIR = PROJ / "results" / "decoy_positive_control"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════

CUTOFF = 12.0
N_ESTIMATORS = 500
RF_RANDOM_STATE = 0
MIN_SAMPLES_LEAF = 5
N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 42
SPLIT_SEED = 123
DERANGEMENT_SEED = 99
TRAIN_RATIO = 0.70
N_COMPLEXES = 1200

# ═══════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════

def bootstrap_auc_ci(y_true, y_score, n_bootstrap=5000, seed=42):
    """Paired bootstrap CI for AUC."""
    n = len(y_true); idx = np.arange(n)
    rng = np.random.RandomState(seed)
    obs = roc_auc_score(y_true, y_score)
    reps = np.zeros(n_bootstrap)
    for i in range(n_bootstrap):
        ix = rng.choice(idx, size=n, replace=True)
        reps[i] = roc_auc_score(y_true[ix], y_score[ix])
    ci = np.percentile(reps, [2.5, 97.5])
    return {"auc": float(obs), "ci_low": float(ci[0]), "ci_high": float(ci[1]),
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
# Derangement generator
# ═══════════════════════════════════════════════════════════════

def random_derangement(n, rng):
    """Generate a random permutation of {0,...,n-1} with no fixed points.

    Uses the rejection-sampling algorithm: generate random permutations
    until one has no fixed points. For n >= 10, P(derangement) -> 1/e ~ 0.368,
    so expected ~2.7 attempts.
    """
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm

# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--lba-dir", type=str, default="data/lba")
    parser.add_argument("--n-complexes", type=int, default=N_COMPLEXES)
    args = parser.parse_args()

    print("=" * 70)
    print("  Decoy Positive Control: Ligand-Permutation Pair Classification")
    print("  Real pairs (y=1) vs Shuffled pairs (y=0)")
    print("=" * 70)

    # ═══════════════════════════════════════════════════════════
    # 1. Load data
    # ═══════════════════════════════════════════════════════════
    print(f"\n[1/5] Loading LBA train data...")
    t0 = time.time()
    dataset = load_atom3d_split(args.lba_dir, "train")
    print(f"  {len(dataset.complexes)} complexes ({time.time()-t0:.0f}s)")

    rng = np.random.RandomState(SPLIT_SEED)
    indices = rng.choice(len(dataset.complexes), size=args.n_complexes, replace=False)
    complexes = [dataset.complexes[i] for i in indices]
    N = len(complexes)
    print(f"  Selected: {N} complexes")

    # ═══════════════════════════════════════════════════════════
    # 2. Create decoy pairs
    # ═══════════════════════════════════════════════════════════
    print(f"\n[2/5] Creating decoy pairs (derangement)...")
    derangement_rng = np.random.RandomState(DERANGEMENT_SEED)
    pi = random_derangement(N, derangement_rng)

    # Verify derangement
    n_fixed = np.sum(pi == np.arange(N))
    print(f"  Fixed points in permutation: {n_fixed} (should be 0)")

    # Build real and decoy Complex objects
    # Real pair: (complexes[i].protein, complexes[i].ligand)
    # Decoy pair: (complexes[i].protein, complexes[pi[i]].ligand)
    from src.data import Complex

    real_pairs = complexes  # already Complex objects
    decoy_pairs = []
    for i in range(N):
        j = pi[i]
        decoy_pairs.append(Complex(
            pdbid=f"{complexes[i].pdbid}_{complexes[j].pdbid}_decoy",
            protein_atoms=complexes[i].protein_atoms,
            ligand_atoms=complexes[j].ligand_atoms,
        ))

    # Check: each protein appears in 1 real + 1 decoy
    real_prot_ids = set(c.pdbid for c in real_pairs)
    decoy_prot_ids = set(c.pdbid.split("_")[0] for c in decoy_pairs)
    # Decoy protein IDs are the first part of the composite pdbid
    overlap = real_prot_ids & decoy_prot_ids if False else set()
    # Actually, the protein atoms in decoy come from complexes[i], so the protein
    # identity is complexes[i].pdbid. Let me verify differently.
    # Protein atoms ref: complexes[i].protein_atoms -> from complex i
    # Ligand atoms ref: complexes[pi[i]].ligand_atoms -> from complex pi[i]
    # So protein i appears in real pair i (with ligand i) and decoy pair ???.
    # Wait, the decoy pairs are indexed by i: decoy_pairs[i] uses protein from i, ligand from pi[i].
    # So protein i appears in: real_pairs[i] AND decoy_pairs[i].
    # Ligand j appears in: real_pairs[j] AND decoy_pairs[pi^{-1}(j)].
    # Yes, each protein and each ligand appears twice (once per class).

    all_pairs = real_pairs + decoy_pairs
    y_all = np.array([1]*N + [0]*N, dtype=int)

    print(f"  Real pairs:    {N}")
    print(f"  Decoy pairs:   {N}")
    print(f"  Total:         {2*N}")
    print(f"  Class balance: {np.mean(y_all):.3f} (should be 0.500)")

    # ═══════════════════════════════════════════════════════════
    # 3. Extract features
    # ═══════════════════════════════════════════════════════════
    print(f"\n[3/5] Extracting features for all {2*N} pairs (this takes a while)...")
    t0 = time.time()

    X_lig_self = extract_self_contact_features(all_pairs, side="ligand", cutoff=CUTOFF)
    print(f"  Ligand self-contacts:  {X_lig_self.shape}  ({time.time()-t0:.0f}s)")

    t1 = time.time()
    X_prot_self = extract_self_contact_features(all_pairs, side="protein", cutoff=CUTOFF)
    print(f"  Protein self-contacts: {X_prot_self.shape}  ({time.time()-t1:.0f}s)")

    t2 = time.time()
    X_cross = extract_cross_contact_features(all_pairs, cutoff=CUTOFF)
    print(f"  Cross-contacts:        {X_cross.shape}  ({time.time()-t2:.0f}s)")

    # Feature sets
    X_po = X_prot_self                         # ProteinOnly: 45d
    X_lo = X_lig_self                          # LigandOnly:  45d
    X_add = np.column_stack([X_lig_self, X_prot_self])  # Additive: 90d
    X_full = np.column_stack([X_add, X_cross])          # Full:     171d

    print(f"  ProteinOnly: {X_po.shape[1]}d")
    print(f"  LigandOnly:  {X_lo.shape[1]}d")
    print(f"  Additive:    {X_add.shape[1]}d")
    print(f"  Full:        {X_full.shape[1]}d")

    # ═══════════════════════════════════════════════════════════
    # 4. Train/test split and evaluation
    # ═══════════════════════════════════════════════════════════
    print(f"\n[4/5] Train/test split and evaluation...")

    # Stratified split: preserve class balance in train and test
    n_train = int(2*N * TRAIN_RATIO)
    perm = np.random.RandomState(SPLIT_SEED).permutation(2*N)
    # Stratify: first N/2 real + N/2 decoy in train, rest in test
    # But since permutation is random, class balance should be ~preserved
    # For a cleaner split: interleave
    real_idx = np.arange(N)
    decoy_idx = np.arange(N, 2*N)
    n_train_real = int(N * TRAIN_RATIO)
    n_train_decoy = int(N * TRAIN_RATIO)

    # Shuffle within each class
    rng_split = np.random.RandomState(SPLIT_SEED + 1)
    real_perm = rng_split.permutation(N)
    decoy_perm = rng_split.permutation(N)

    train_idx = np.concatenate([
        real_idx[real_perm[:n_train_real]],
        decoy_idx[decoy_perm[:n_train_decoy]],
    ])
    test_idx = np.concatenate([
        real_idx[real_perm[n_train_real:]],
        decoy_idx[decoy_perm[n_train_decoy:]],
    ])

    # Shuffle train and test indices so models don't see blocks
    train_idx = rng_split.permutation(train_idx)
    test_idx = rng_split.permutation(test_idx)

    print(f"  Train: {len(train_idx)} (real={np.mean(y_all[train_idx]==1):.3f})")
    print(f"  Test:  {len(test_idx)} (real={np.mean(y_all[test_idx]==1):.3f})")

    # ═══════════════════════════════════════════════════════════
    # 5. Train models and evaluate
    # ═══════════════════════════════════════════════════════════
    print(f"\n[5/5] Training models and computing AUC...")

    models = {}
    results = {}

    configs = [
        ("ProteinOnly", X_po, "45d protein self-contacts"),
        ("LigandOnly", X_lo, "45d ligand self-contacts"),
        ("Additive", X_add, "90d self-contacts [lig | prot]"),
        ("Full", X_full, "171d [lig-self | prot-self | cross]"),
    ]

    for name, X, desc in configs:
        t0 = time.time()
        rf = RandomForestClassifier(
            n_estimators=N_ESTIMATORS, random_state=RF_RANDOM_STATE,
            n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF, class_weight="balanced")
        rf.fit(X[train_idx], y_all[train_idx])

        y_prob = rf.predict_proba(X[test_idx])[:, 1]
        y_pred = rf.predict(X[test_idx])

        auc_result = bootstrap_auc_ci(y_all[test_idx], y_prob,
                                       N_BOOTSTRAP, BOOTSTRAP_SEED)
        acc = accuracy_score(y_all[test_idx], y_pred)

        # Check: does this model beat chance?
        # For AUC, chance = 0.50
        auc_sig = auc_result["ci_low"] > 0.50

        results[name] = {
            "description": desc,
            "n_features": X.shape[1],
            "accuracy": float(acc),
            "auc": auc_result["auc"],
            "auc_ci_low": auc_result["ci_low"],
            "auc_ci_high": auc_result["ci_high"],
            "auc_se": auc_result["se"],
            "beats_chance": auc_sig,
        }

        print(f"  {name:<14s} ({desc}):")
        print(f"    AUC = {auc_result['auc']:.4f}  "
              f"CI=[{auc_result['ci_low']:.4f}, {auc_result['ci_high']:.4f}]  "
              f"Acc={acc:.4f}  "
              f"{'SIGNIFICANT' if auc_sig else 'ns'}  "
              f"({time.time()-t0:.0f}s)")

    # ═══════════════════════════════════════════════════════════
    # Gate checks
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"  GATE CHECKS")
    print(f"{'='*70}")

    # G1: ProteinOnly AUC ~ 0.50
    g1_pass = abs(results["ProteinOnly"]["auc"] - 0.50) < 0.05 or \
              not results["ProteinOnly"]["beats_chance"]
    print(f"\n  G1 (ProteinOnly AUC ~ 0.50):")
    print(f"    AUC = {results['ProteinOnly']['auc']:.4f}  "
          f"CI=[{results['ProteinOnly']['auc_ci_low']:.4f}, "
          f"{results['ProteinOnly']['auc_ci_high']:.4f}]")
    print(f"    -> {'PASS' if g1_pass else 'FAIL -- protein bias detected!'}")

    # G2: LigandOnly AUC ~ 0.50
    g2_pass = abs(results["LigandOnly"]["auc"] - 0.50) < 0.05 or \
              not results["LigandOnly"]["beats_chance"]
    print(f"\n  G2 (LigandOnly AUC ~ 0.50):")
    print(f"    AUC = {results['LigandOnly']['auc']:.4f}  "
          f"CI=[{results['LigandOnly']['auc_ci_low']:.4f}, "
          f"{results['LigandOnly']['auc_ci_high']:.4f}]")
    print(f"    -> {'PASS' if g2_pass else 'FAIL -- ligand bias detected!'}")

    # G3: Additive AUC ~ 0.50
    g3_pass = abs(results["Additive"]["auc"] - 0.50) < 0.05 or \
              not results["Additive"]["beats_chance"]
    print(f"\n  G3 (Additive AUC ~ 0.50):")
    print(f"    AUC = {results['Additive']['auc']:.4f}  "
          f"CI=[{results['Additive']['auc_ci_low']:.4f}, "
          f"{results['Additive']['auc_ci_high']:.4f}]")
    print(f"    -> {'PASS' if g3_pass else 'FAIL -- self-contact leakage detected!'}")

    # G4: Full AUC >> 0.50
    g4_pass = results["Full"]["beats_chance"]
    print(f"\n  G4 (Full AUC >> 0.50):")
    print(f"    AUC = {results['Full']['auc']:.4f}  "
          f"CI=[{results['Full']['auc_ci_low']:.4f}, "
          f"{results['Full']['auc_ci_high']:.4f}]")
    print(f"    -> {'PASS -- interaction IS identifiable!' if g4_pass else 'FAIL -- cannot detect interaction'}")

    all_gates = g1_pass and g2_pass and g3_pass and g4_pass

    # ═══════════════════════════════════════════════════════════
    # Verdict
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"  VERDICT")
    print(f"{'='*70}")

    print(f"""
  Experimental design: {2*N} protein-ligand pairs (N={N} real + N decoy).
  Decoy pairs created by derangement (no fixed points, seed={DERANGEMENT_SEED}).
  Each protein and each ligand appears once per class.

  Gate summary:
    G1 (ProteinOnly AUC ~ 0.5): {'PASS' if g1_pass else 'FAIL'}
    G2 (LigandOnly  AUC ~ 0.5): {'PASS' if g2_pass else 'FAIL'}
    G3 (Additive    AUC ~ 0.5): {'PASS' if g3_pass else 'FAIL'}
    G4 (Full        AUC > 0.5): {'PASS' if g4_pass else 'FAIL'}
""")

    if all_gates:
        print(f"""  >>> ALL GATES PASS.
  >>> Cross-contact features carry UNIQUE discriminative information
  >>> about protein-ligand pairing that is NOT recoverable from
  >>> self-contacts alone.
  >>> The interaction subspace H_int is non-empty AND relevant.
  >>> Identifiability VALIDATED in real feature space.
""")
    elif g1_pass and g2_pass and g3_pass and not g4_pass:
        full_auc = results["Full"]["auc"]
        print(f"""  >>> G1-G3 PASS, G4 FAILS (Full AUC = {full_auc:.4f}, ns).
  >>> Cross-contact features CANNOT distinguish real from decoy pairs.
  >>> Possible interpretations:
  >>>   (a) The 81-dim element-pair contact-count representation is
  >>>       too coarse to encode geometric complementarity.
  >>>   (b) Real and decoy cross-contact patterns are too similar
  >>>       (the shuffling doesn't break the contact pattern enough).
  >>>   (c) The interaction subspace H_int exists but carries
  >>>       negligible signal for this task.
  >>> In any case: the identifiability framework is sound, but the
  >>> current feature extractor may not capture the interaction.
""")
    else:
        print(f"""  >>> SOME GATES FAIL. Review the pattern:
  >>>   - G1/G2 failures: marginal distributions not fully preserved
  >>>     by shuffling (unlikely with derangement; check for bugs).
  >>>   - G3 failure: self-contact features carry pairing information
  >>>     through induced-fit geometric coupling. This indicates
  >>>     that phi_p and phi_l are not independent in holo structures.
""")

    # ═══════════════════════════════════════════════════════════
    # Save
    # ═══════════════════════════════════════════════════════════

    output = {
        "config": {
            "n_complexes": N,
            "n_pairs_total": 2*N,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "derangement_seed": DERANGEMENT_SEED,
            "split_seed": SPLIT_SEED,
            "rf_trees": N_ESTIMATORS,
            "rf_min_samples_leaf": MIN_SAMPLES_LEAF,
            "n_bootstrap": N_BOOTSTRAP,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "design": "Ligand-permutation derangement, binary classification",
            "real_pairs": "co-crystal complexes from LBA-30 train",
            "decoy_pairs": "protein i + ligand pi(i) where pi is a derangement",
        },
        "results": results,
        "gates": {
            "G1_protein_only_auc_50": g1_pass,
            "G2_ligand_only_auc_50": g2_pass,
            "G3_additive_auc_50": g3_pass,
            "G4_full_auc_gt_50": g4_pass,
            "all_pass": all_gates,
        },
        "verdict": (
            "VALIDATED: interaction identifiable in real feature space"
            if all_gates else
            "INCONCLUSIVE: full model cannot detect pairing signal"
            if (g1_pass and g2_pass and g3_pass and not g4_pass) else
            "GATE FAILURE: marginal distributions not fully preserved"
        ),
    }

    json_path = OUT_DIR / "decoy_results.json"
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"Saved: {json_path}")

    # CSV
    csv_path = OUT_DIR / "decoy_summary.csv"
    with open(csv_path, "w") as f:
        f.write("model,auc,ci_low,ci_high,accuracy,beats_chance\n")
        for name in ["ProteinOnly", "LigandOnly", "Additive", "Full"]:
            r = results[name]
            f.write(f"{name},{r['auc']:.6f},{r['auc_ci_low']:.6f},"
                    f"{r['auc_ci_high']:.6f},{r['accuracy']:.6f},{r['beats_chance']}\n")
    print(f"Saved: {csv_path}")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
