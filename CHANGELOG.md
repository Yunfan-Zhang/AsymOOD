# Release Notes

## Public AAAI 2027 Release

This release is based on the submitted PASCL/COCL source supplement. Core
EHNO/EDFT calculations, class partitions, backbones, and six training presets
are retained. The following release fixes are recorded for reproducibility:

- FPR@95 now measures OOD acceptance at >=95% ID recall, matching the paper's
  definition. The supplement computed ID rejection at approximately 95% OOD
  recall. These are different operating points: re-evaluate old checkpoints
  for the corrected metric rather than comparing old and new FPR95 values.
  This correction does not retrain models or change AUROC/AUPR definitions.
- CIFAR evaluation excludes the ID dataset from the OOD set list and requires
  all six OOD benchmark lists, avoiding an ID-only evaluation error or silent
  reporting of an incomplete benchmark. It also reports an unweighted mean.
- CUDA checkpoint resume restores RNG tensors on the CPU, as required by
  PyTorch's RNG-state APIs.
- Resume rejects incompatible training settings before overwriting the saved
  run configuration.
- Distributed validation synchronizes model buffers once and evaluates the
  unwrapped model, allowing uneven validation shards without per-batch DDP
  collectives. Rank zero also determines the shared run directory.
- Public documentation replaces anonymous-review instructions and tests.
  Citation metadata, ignore rules, license files, and regression tests are
  included. Python 3.10 test environments use the tomli fallback.

The publication tables have not been regenerated as part of this cleanup.
Unit and synthetic workflow tests are not a substitute for full dataset runs.
