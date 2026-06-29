"""
PLB-Bench: Protein-Ligand Binding Affinity Benchmark.

A reproducible, anti-leakage benchmark for scoring protein-ligand binding
affinity predictors, with built-in bias diagnostics.

Key modules:
  data          — Atom3D LBA & LP-PDBBind data loaders
  methods       — AffinityPredictor interface + traditional baselines
  deep_methods  — 3D-CNN & GNN deep learning models
  evaluate      — evaluation utilities & benchmark runner
"""

from .data import Atom, Complex, Dataset, load_atom3d_split, load_split
from .methods import AffinityPredictor, MeanBaseline, RFScore, LigandOnly, ProteinOnly
from .deep_methods import (
    CNN3D_Affinity, GNN_Affinity,
    evaluate, run_deep_benchmark, summarize_results,
)

__version__ = "1.0.0"
