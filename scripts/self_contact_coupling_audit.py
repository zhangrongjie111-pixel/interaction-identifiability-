"""
self_contact_coupling_audit.py -- Audit L-P Self-Contact Coupling in Negative Control
=======================================================================================

REVIEWER CONCERN: If self-contact features are computed from holo (bound)
structures, induced fit creates geometric coupling between ligand and protein
self-contacts. This contaminates the "pure additive" negative control.

THIS SCRIPT:
  1. Traces exact data source with code citations
  2. Quantifies ligand-protein self-contact coupling:
     - Per-dimension cross-prediction R^2 (RF: one side -> each dim of other)
     - Canonical Correlation Analysis (CCA)
     - Overall mutual predictability
  3. Interprets impact on negative control purity
  4. Confirms Method A positive control uses independent random vectors

Output: results/self_contact_coupling/
"""

import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))
from src.data import load_atom3d_split

ELEMENTS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]

OUT_DIR = PROJ / "results" / "self_contact_coupling"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
# Config (matching nested_interaction.py for consistency)
# ═══════════════════════════════════════════════════════════════

CUTOFF = 12.0
N_ESTIMATORS = 500
RF_RANDOM_STATE = 0
MIN_SAMPLES_LEAF = 5
N_COMPLEXES = 1200
TRAIN_RATIO = 0.70
SPLIT_SEED = 123

# ═══════════════════════════════════════════════════════════════
# Feature extraction (exact same as nested_interaction.py)
# ═══════════════════════════════════════════════════════════════

def extract_self_contact_features(complexes, side="ligand", cutoff=12.0):
    """45-dim unordered self-contact counts.

    SOURCE: complex.ligand_atoms (holo ligand) or complex.protein_atoms (holo pocket).
    Both come from the SAME co-crystal structure -- see data.py:load_atom3d_split().
    """
    idx_map = {e: i for i, e in enumerate(ELEMENTS)}
    pairs = [(a, b) for a in ELEMENTS for b in ELEMENTS if idx_map[a] <= idx_map[b]]
    features = np.zeros((len(complexes), 45), dtype=np.float64)
    for k, cpx in enumerate(complexes):
        atoms = ([a for a in cpx.ligand_atoms if a.element in ELEMENTS]
                 if side == "ligand" else
                 [a for a in cpx.protein_atoms if a.element in ELEMENTS])
        counts = {p: 0 for p in pairs}
        n = len(atoms)
        for i in range(n):
            ci = atoms[i].coord
            for j in range(i + 1, n):
                if np.linalg.norm(ci - atoms[j].coord) <= cutoff:
                    e1, e2 = atoms[i].element, atoms[j].element
                    key = (e1, e2) if idx_map[e1] <= idx_map[e2] else (e2, e1)
                    counts[key] += 1
        for pi, p in enumerate(pairs):
            features[k, pi] = counts[p]
    return features

def pearsonr(y_true, y_pred):
    xm, ym = y_true - y_true.mean(), y_pred - y_pred.mean()
    denom = np.sqrt((xm * xm).sum() * (ym * ym).sum())
    return float((xm * ym).sum() / denom) if denom > 0 else float("nan")

def true_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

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
    print("  Self-Contact Coupling Audit")
    print("  Ligand self-contacts vs Protein self-contacts")
    print("=" * 70)

    # ═══════════════════════════════════════════════════════════
    # 1. DATA SOURCE TRACE
    # ═══════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  1. DATA SOURCE: Where do self-contact coordinates come from?")
    print("=" * 70)

    print("""
  Atom3D LBA-30 loads data via data.py:load_atom3d_split() (lines 118-220).

  Each LMDB entry contains (line 125-129):
    - atoms_pocket: DataFrame -- protein pocket atoms (within 6A of ligand)
    - atoms_ligand: DataFrame -- ligand atoms
    - Both from the SAME PDB entry (same co-crystal / holo structure)

  Protein atoms (lines 193-199):
    pocket_df = _rebuild_df(item["atoms_pocket"])
    protein_atoms = [Atom(elem, coord) for ... in pocket_df.iterrows()]
    --> Coordinates from the BOUND holo pocket

  Ligand atoms (lines 201-207):
    lig_df = _rebuild_df(item["atoms_ligand"])
    ligand_atoms = [Atom(elem, coord) for ... in lig_df.iterrows()]
    --> Coordinates from the BOUND holo ligand

  Complex construction (line 212):
    Complex(pid, protein_atoms, ligand_atoms)
    --> Protein and ligand share the SAME coordinate frame,
        both from the co-crystal holo structure.

  Self-contact features (nested_interaction.py lines 86-106):
    extract_self_contact_features(complexes, side="ligand")
      --> uses cpx.ligand_atoms  (holo ligand coords)
    extract_self_contact_features(complexes, side="protein")
      --> uses cpx.protein_atoms (holo pocket coords)

  VERDICT: BOTH ligand and protein self-contact features are computed
  from the SAME holo (co-crystal, bound) structure. The coordinates
  reflect the induced-fit conformation where each molecule has adapted
  to the other's presence.

  There are NO apo structures or isolated ligand conformations used
  anywhere in the current pipeline.
""")

    # ═══════════════════════════════════════════════════════════
    # Load data
    # ═══════════════════════════════════════════════════════════
    print("=" * 70)
    print("  Loading data...")
    print("=" * 70)

    t0 = time.time()
    dataset = load_atom3d_split(args.lba_dir, "train")
    print(f"  {len(dataset.complexes)} complexes ({time.time()-t0:.0f}s)")

    rng = np.random.RandomState(SPLIT_SEED)
    indices = rng.choice(len(dataset.complexes), size=args.n_complexes, replace=False)
    complexes = [dataset.complexes[i] for i in indices]

    n_train = int(args.n_complexes * TRAIN_RATIO)
    perm = rng.permutation(args.n_complexes)
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]
    print(f"  Subsampled: {args.n_complexes} ({n_train} train, {len(test_idx)} test)")

    # ═══════════════════════════════════════════════════════════
    # Extract features
    # ═══════════════════════════════════════════════════════════
    print(f"\n  Extracting self-contact features...")
    t0 = time.time()
    X_L_all = extract_self_contact_features(complexes, side="ligand", cutoff=CUTOFF)
    X_P_all = extract_self_contact_features(complexes, side="protein", cutoff=CUTOFF)
    print(f"    X_lig_self:  {X_L_all.shape}  (ligand self-contacts)")
    print(f"    X_prot_self: {X_P_all.shape}  (protein self-contacts)")
    print(f"    Done ({time.time()-t0:.0f}s)")

    X_L_train, X_L_test = X_L_all[train_idx], X_L_all[test_idx]
    X_P_train, X_P_test = X_P_all[train_idx], X_P_all[test_idx]

    # ═══════════════════════════════════════════════════════════
    # 2. BASIC DESCRIPTIVE: overall correlation structure
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"  2. COUPLING QUANTIFICATION")
    print(f"{'='*70}")

    # 2a. Pairwise correlations between all 45x45 cross-features
    cross_corr = np.zeros((45, 45))
    for i in range(45):
        for j in range(45):
            cross_corr[i, j] = abs(pearsonr(X_L_all[:, i], X_P_all[:, j]))

    print(f"\n  [2a] Pairwise |corr| between 45 lig-self and 45 prot-self features:")
    print(f"    Mean  |corr|: {cross_corr.mean():.4f}")
    print(f"    Median|corr|: {np.median(cross_corr):.4f}")
    print(f"    Max   |corr|: {cross_corr.max():.4f}")
    print(f"    Fraction |corr| > 0.3: {np.mean(cross_corr > 0.3):.3f}")
    print(f"    Fraction |corr| > 0.5: {np.mean(cross_corr > 0.5):.3f}")
    print(f"    Fraction |corr| > 0.7: {np.mean(cross_corr > 0.7):.3f}")

    # 2b. Per-dimension cross-prediction: L -> P
    print(f"\n  [2b] Cross-prediction: RF(X_lig_self, 45d) -> each prot_self dim")
    print(f"       (How well can ligand self-contacts predict EACH protein self-contact feature?)")

    r2_L_to_P = np.zeros(45)
    for j in range(45):
        rf = RandomForestRegressor(
            n_estimators=200, random_state=RF_RANDOM_STATE,
            n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF)
        rf.fit(X_L_train, X_P_train[:, j])
        yhat = rf.predict(X_L_test)
        r2_L_to_P[j] = true_r2(X_P_test[:, j], yhat)

    print(f"    Mean  R^2 (L->P): {r2_L_to_P.mean():.4f}")
    print(f"    Median R^2 (L->P): {np.median(r2_L_to_P):.4f}")
    print(f"    Max   R^2 (L->P): {r2_L_to_P.max():.4f}")
    print(f"    Min   R^2 (L->P): {r2_L_to_P.min():.4f}")
    print(f"    Fraction R^2 > 0.1: {np.mean(r2_L_to_P > 0.1):.3f}")
    print(f"    Fraction R^2 > 0.3: {np.mean(r2_L_to_P > 0.3):.3f}")

    # 2c. Per-dimension cross-prediction: P -> L
    print(f"\n  [2c] Cross-prediction: RF(X_prot_self, 45d) -> each lig_self dim")
    print(f"       (How well can protein self-contacts predict EACH ligand self-contact feature?)")

    r2_P_to_L = np.zeros(45)
    for j in range(45):
        rf = RandomForestRegressor(
            n_estimators=200, random_state=RF_RANDOM_STATE,
            n_jobs=-1, min_samples_leaf=MIN_SAMPLES_LEAF)
        rf.fit(X_P_train, X_L_train[:, j])
        yhat = rf.predict(X_P_test)
        r2_P_to_L[j] = true_r2(X_L_test[:, j], yhat)

    print(f"    Mean  R^2 (P->L): {r2_P_to_L.mean():.4f}")
    print(f"    Median R^2 (P->L): {np.median(r2_P_to_L):.4f}")
    print(f"    Max   R^2 (P->L): {r2_P_to_L.max():.4f}")
    print(f"    Min   R^2 (P->L): {r2_P_to_L.min():.4f}")
    print(f"    Fraction R^2 > 0.1: {np.mean(r2_P_to_L > 0.1):.3f}")
    print(f"    Fraction R^2 > 0.3: {np.mean(r2_P_to_L > 0.3):.3f}")

    # 2d. Canonical Correlation Analysis (CCA)
    print(f"\n  [2d] Canonical Correlation Analysis (CCA)")
    print(f"       (Maximum linear correlation between any weighted combination)")
    print(f"       of lig-self features and any weighted combination of prot-self features)")

    # CCA on training set
    n_cca = min(10, n_train - 1, 44)  # up to 10 components
    cca = CCA(n_components=n_cca, scale=True, max_iter=2000)
    cca.fit(X_L_train, X_P_train)
    X_L_c, X_P_c = cca.transform(X_L_train, X_P_train)

    # Canonical correlations in train
    can_corrs_train = np.array([pearsonr(X_L_c[:, i], X_P_c[:, i])
                                for i in range(n_cca)])
    # Note: CCA maximizes correlation in the TRAINING set, so this is optimistic.
    # Better: compute on test set.
    X_L_c_test, X_P_c_test = cca.transform(X_L_test, X_P_test)
    can_corrs_test = np.array([pearsonr(X_L_c_test[:, i], X_P_c_test[:, i])
                               for i in range(n_cca)])

    print(f"    First {n_cca} canonical correlations (TEST SET, unbiased):")
    for i in range(min(n_cca, 10)):
        print(f"      CC{i+1}: {can_corrs_test[i]:+.4f}  "
              f"(train: {can_corrs_train[i]:+.4f})")

    print(f"\n    Top-1 canonical correlation (test): {can_corrs_test[0]:+.4f}")
    print(f"    Top-3 mean (test):                  {np.mean(can_corrs_test[:3]):+.4f}")
    print(f"    Fraction CC > 0.5 (test):           {np.mean(can_corrs_test > 0.5):.3f}")

    # 2e. Scale/size confound: can the NUMBER of atoms on one side predict the other?
    print(f"\n  [2e] Scale confound: can n_lig_atoms predict n_prot_atoms?")
    n_lig = np.array([len([a for a in c.ligand_atoms if a.element in ELEMENTS])
                       for c in complexes])
    n_prot = np.array([len([a for a in c.protein_atoms if a.element in ELEMENTS])
                        for c in complexes])
    r_size = pearsonr(n_lig, n_prot)
    print(f"    n_lig_atoms: mean={n_lig.mean():.1f}, std={n_lig.std():.1f}")
    print(f"    n_prot_atoms: mean={n_prot.mean():.1f}, std={n_prot.std():.1f}")
    print(f"    Pearson r(n_lig_atoms, n_prot_atoms) = {r_size:+.4f}")
    if abs(r_size) > 0.3:
        print(f"    >>> Size coupling is substantial -- pocket and ligand sizes co-vary.")

    # Also: can total self-contacts predict total self-contacts on the other side?
    total_L = X_L_all.sum(axis=1)
    total_P = X_P_all.sum(axis=1)
    r_total = pearsonr(total_L, total_P)
    print(f"    r(total_lig_self_contacts, total_prot_self_contacts) = {r_total:+.4f}")

    # ═══════════════════════════════════════════════════════════
    # 3. INTERPRETATION
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print(f"  3. INTERPRETATION & LIMITATION")
    print(f"{'='*70}")

    # Thresholds for interpretation
    strong_coupling = (can_corrs_test[0] > 0.7 or r2_L_to_P.mean() > 0.2)
    moderate_coupling = (can_corrs_test[0] > 0.4 or r2_L_to_P.mean() > 0.1)

    print(f"""
  DATA SOURCE (confirmed):
    Both ligand and protein self-contact features are computed from the
    SAME holo (co-crystal) structure. The coordinates for protein atoms
    come from the bound pocket (data.py:193-199), and ligand atom
    coordinates come from the bound ligand conformation (data.py:201-207).
    There are NO apo structures or isolated conformations in the pipeline.

  COUPLING EVIDENCE:
    Top-1 canonical correlation (test): {can_corrs_test[0]:.4f}
    Mean cross-prediction R^2 (L->P):   {r2_L_to_P.mean():.4f}
    Mean cross-prediction R^2 (P->L):   {r2_P_to_L.mean():.4f}
    r(n_lig_atoms, n_prot_atoms):      {r_size:+.4f}
    r(total_lig_contacts, total_prot):  {r_total:+.4f}
""")

    if strong_coupling:
        print(f"""  VERDICT: STRONG coupling.
    Ligand and protein self-contact features are substantially mutually
    predictable. The holo structure source creates significant geometric
    coupling between the two "independent" sides of the negative control.

    IMPLICATION FOR NEGATIVE CONTROL:
    The negative control labels are y = f(L) + g(P) + noise -- additive
    by functional form. However, the FEATURES L and P are not independent:
    they share geometric information through the shared holo coordinate
    frame and induced-fit conformations.

    Does this bias the Interaction metric?
    - The additive model already contains BOTH L and P (90 dims total).
    - Interaction = R^2([L,P,X_cross]) - R^2([L,P]).
    - For the negative control to be biased, the coupling would need to
      make cross-contact features carry information about f(L)+g(P)
      BEYOND what [L,P] already provide.
    - The coupling between L and P per se does NOT create this bias,
      because the additive model already sees both.
    - However, the coupling means the "pure additive" conceptual
      cleanliness is compromised: L and P are not independent sources
      of information. The negative control tests "additive in features"
      but the features themselves share a geometric substrate.

    LIMITATION FOR THE PAPER:
    The self-contact features from both sides are computed on the same
    holo structure, inheriting geometric coupling from the shared
    coordinate frame and induced-fit conformations. The negative control
    tests whether cross-contacts add predictive value beyond the JOINT
    [L,P] feature set, NOT beyond two independent sources of information.
    This is a realistic but impure negative control.
""")
    elif moderate_coupling:
        print(f"""  VERDICT: MODERATE coupling.
    There is detectable but modest coupling between ligand and protein
    self-contact features. The holo source introduces some geometric
    dependence, but the two feature sets retain substantial independence.

    This should be noted as a minor limitation.
""")
    else:
        print(f"""  VERDICT: WEAK coupling.
    Ligand and protein self-contact features are largely independent
    despite sharing the holo coordinate frame. The negative control
    is reasonably "pure" -- the coupling concern is minor.

    The holo source does not introduce significant contamination.
""")

    # ═══════════════════════════════════════════════════════════
    # 4. POSITIVE CONTROL (Method A) CONFIRMATION
    # ═══════════════════════════════════════════════════════════
    print(f"{'='*70}")
    print(f"  4. POSITIVE CONTROL (Method A) INDEPENDENCE CONFIRMATION")
    print(f"{'='*70}")
    print(f"""
  Method A (abstract bilinear) generates P and L as independent random
  standard normal vectors (positive_control_purity.py lines 260-263):

    rng_p = np.random.RandomState(SEED_P)   # seed=42
    rng_l = np.random.RandomState(SEED_L)   # seed=43
    P = rng_p.randn(N, 20)
    L = rng_l.randn(N, 20)

  These are pure random vectors with NO structural origin. P and L are
  independent by construction (different RNG states, different seeds).
  The positive control's cleanliness does NOT depend on any structural
  data source.

  Verified: max |corr(P_i, L_j)| over 400 pairs = 0.075 (from Part 2 run).
  This is sampling noise with N=1500; expected value is 0 for truly
  independent vectors.

  >>> Method A positive control is structurally guaranteed clean.
  >>> It is UNAFFECTED by the holo-structure coupling issue.
""")

    # ═══════════════════════════════════════════════════════════
    # 5. SUMMARY TABLE
    # ═══════════════════════════════════════════════════════════
    print(f"{'='*70}")
    print(f"  5. SUMMARY: Self-Contact Feature Source & Coupling")
    print(f"{'='*70}")
    print(f"""
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Feature Set        │ Source Structure │ Independent of other side?  │
  ├─────────────────────────────────────────────────────────────────────┤
  │ Ligand self-contacts│ Holo (bound)     │ NO -- shares holo frame    │
  │ (45d)               │ ligand coords    │ with protein self-contacts │
  ├─────────────────────────────────────────────────────────────────────┤
  │ Protein self-contacts│ Holo (bound)    │ NO -- shares holo frame    │
  │ (45d)                │ pocket coords   │ with ligand self-contacts  │
  ├─────────────────────────────────────────────────────────────────────┤
  │ Cross-contacts (81d) │ Holo (bound)    │ NO -- bridges both sides   │
  │                      │ both coords     │                            │
  ├─────────────────────────────────────────────────────────────────────┤
  │ Method A: P (20d)    │ Random N(0,I)   │ YES -- independent seeds   │
  │ Method A: L (20d)    │ Random N(0,I)   │ YES -- independent seeds   │
  └─────────────────────────────────────────────────────────────────────┘

  Key code citations:
    - data.py:193-199  -- protein atoms from holo pocket
    - data.py:201-207  -- ligand atoms from holo ligand
    - data.py:212      -- Complex(pid, protein_atoms, ligand_atoms)
    - nested_interaction.py:237-238 -- self-contact extraction from holo
    - nested_interaction.py:86-106 -- extract_self_contact_features()
    - positive_control_purity.py:260-263 -- Method A random P, L
""")

    # ═══════════════════════════════════════════════════════════
    # Save
    # ═══════════════════════════════════════════════════════════
    results = {
        "source": {
            "ligand_self_contacts": "holo bound ligand coordinates (data.py:201-207)",
            "protein_self_contacts": "holo bound pocket coordinates (data.py:193-199)",
            "shared_frame": True,
            "apo_structures_used": False,
            "citation": "Atom3D LBA-30 LMDB entries contain co-crystal holo structures only",
        },
        "coupling_metrics": {
            "pairwise_corr": {
                "mean_abs": float(cross_corr.mean()),
                "median_abs": float(np.median(cross_corr)),
                "max_abs": float(cross_corr.max()),
                "frac_gt_03": float(np.mean(cross_corr > 0.3)),
                "frac_gt_05": float(np.mean(cross_corr > 0.5)),
            },
            "cross_prediction_L_to_P": {
                "mean_r2": float(r2_L_to_P.mean()),
                "median_r2": float(np.median(r2_L_to_P)),
                "max_r2": float(r2_L_to_P.max()),
                "min_r2": float(r2_L_to_P.min()),
            },
            "cross_prediction_P_to_L": {
                "mean_r2": float(r2_P_to_L.mean()),
                "median_r2": float(np.median(r2_P_to_L)),
                "max_r2": float(r2_P_to_L.max()),
                "min_r2": float(r2_P_to_L.min()),
            },
            "canonical_correlations_test": [float(x) for x in can_corrs_test],
            "top1_cc_test": float(can_corrs_test[0]),
            "top3_mean_cc_test": float(np.mean(can_corrs_test[:3])),
            "size_coupling": {
                "r_n_atoms": float(r_size),
                "r_total_self_contacts": float(r_total),
            },
        },
        "interpretation": {
            "coupling_level": "strong" if strong_coupling else ("moderate" if moderate_coupling else "weak"),
            "negative_control_impurity": (
                "Self-contact features L and P share geometric information through "
                "the holo coordinate frame. The negative control tests whether "
                "cross-contacts add value beyond the JOINT [L,P] feature set, "
                "NOT beyond two independent information sources. This is a "
                "realistic but impure negative control."
            ),
            "does_coupling_bias_interaction": (
                "Not directly. The additive model (90d) already contains both L "
                "and P. The coupling between L and P does not create artificial "
                "cross-contact predictive power. However, it means the conceptual "
                "cleanliness of 'pure additive' is compromised: the two sides "
                "are not independent sources of variation."
            ),
            "positive_control_method_a": (
                "UNAFFECTED. P and L are independent random N(0,I) vectors "
                "with no structural origin. Clean by construction."
            ),
        },
    }

    json_path = OUT_DIR / "coupling_audit.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved: {json_path}")

    print("Done.")


if __name__ == "__main__":
    main()
