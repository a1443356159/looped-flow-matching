# Aggregate paper data

This directory contains the numerical values reported in the paper and
supplement, in machine-readable form. It intentionally contains only aggregate
metrics and public experiment settings. Generated images, model outputs,
per-prompt evaluator answers, cluster logs, model weights, and private paths are
not included.

- `main_results.csv` contains the revised Table 1 and Table 2 results and
  the VAE transfer comparison.
- `main_quality_by_seed.csv` contains the six aggregate metrics by model,
  method, and sampling seed, with the GenEval evaluator device. Table 2
  shares the no-loop rows with Table 1.
- `figure_1_points.csv` contains the nine Scale-RAE DiT2.4B points from the
  right panel of Figure 1. Quality preserves seed-42 scores with CPU
  GenEval. The looped points use layers 12–19. The 50-step schedule runs
  49 Euler updates.
- `cfg_results.csv` contains the DiT2.4B appendix CFG comparison. Quality
  averages seeds 42, 43, and 44. Empty timing cells indicate settings
  without a matched generation-call measurement.
- `scale_rae_1p5b_ablations.csv`: outer-step, sampling-progress, loop-count,
  layer-range, and Loop Guidance sweeps.
- `raev2_ablations.csv`: layer-range and Loop Guidance sweeps for the public
  RAE-SigLIP2-B/DDT proxy.
- `sparsifier_results.csv`: the paper's sparsifier comparison.

Tables 1 and 2 use the equal-weight means of seeds 42, 43, and 44 for
DiT2.4B and the 615M proxy, with GPU GenEval. DiT9.8B uses the original
seed-42 scores with CPU GenEval. The original ablations use seed 42.

Tables 1 and 2, Figure 1, the outer-step ablation, and the available CFG
latencies all use batch-1 generation-call seconds per image. Other
ablations retain their original timing batches. See the [reproduction
guide](../REPRODUCE.md#8-reproduce-the-timing-protocol) for the generation
boundary, hardware, precision, and repetition counts.
