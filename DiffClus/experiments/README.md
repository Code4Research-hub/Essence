# Experiments

This directory is for the paper's ablation and baseline-comparison scripts:

- **Sampling-rule ablation** (No gate / w/o gate 1 / w/o gate 2 / Dual gates,
  plus the count-matched and global-top-k controls)
- **Finetuning ablation** (Phase 1 only vs. full model)
- **Diffusion-pool purity experiment** (vs. untrained-embedding KNN pool)
- **Baseline trustworthiness comparison** (AFGRL/MAGI/S3GC/HomoGCL positive-
  selection mechanisms plugged into the same shared encoder/training loop)

These were developed as self-contained standalone scripts during the paper's
experimentation phase and currently duplicate some of `diffcon/`'s core logic
(dataset loading, pool construction, encoder) rather than importing it
directly. If you're extending this repo, the cleaner path going forward is to
have each experiment script `from diffcon.data import load_dataset`, etc.,
rather than maintaining separate copies of the same functions -- worth doing
before adding new experiments, to avoid the core logic silently drifting
out of sync between the main package and the experiment scripts.

Drop your versions of `motivation_experiments.py`, `selection_rule_ablation.py`,
and `baseline_trust_experiment.py` here as a starting point.
