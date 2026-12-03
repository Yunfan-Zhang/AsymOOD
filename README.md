# AsymOOD

Official implementation of **Asymmetric Perturbation for Long-Tailed Out-of-Distribution Detection**, accepted at **AAAI 2027**.

**Yunfan Zhang, Yiu-ming Cheung, Yufei Peng, Mingjie Zhao**

Department of Computer Science, Hong Kong Baptist University

## Overview

Long-tailed training creates two related difficulties: unseen OOD inputs can be accepted as frequent head classes, while valid inputs from scarce tail classes can be rejected as OOD. **AsymOOD** addresses these difficulties through two asymmetric, training-time feature perturbations.

![AsymOOD framework](assets/asymood-framework.png)

- **EHNO: Exposing Head-Near Outliers.** Select auxiliary OOD samples whose highest **ID-class** logit belongs to a head class. Take one normalized gradient-ascent step on the temperature-scaled log-sum-exp of the head logits. Train on the resulting hard features with their original OOD targets, together with the clean auxiliary samples.
- **EDFT: Expanding Distributional Features for Tail.** Starting from zero perturbation, maximize the base method's ID-side loss around tail features using projected L2 gradient ascent. Keep head/medium features fixed and preserve the original ID labels.

The training objective is the perturbed ID loss plus the weighted EHNO OOD loss. The base method supplies its classification, representation, and OOD objectives. Perturbations are detached from the inner search before the outer update; gradients still reach the encoder and classifier. Both perturbations are removed at inference.

This release includes **PASCL** and **COCL** on **CIFAR-10-LT, CIFAR-100-LT, and ImageNet-LT**. PATT and EAT experiments discussed in the paper are outside this source release.

## Installation

Python **3.11 is recommended** (source requires 3.10+). The release tests were run with Python 3.11, PyTorch 2.8.0, and torchvision 0.23.0. Install a compatible PyTorch/torchvision pair for your hardware using the [official PyTorch instructions](https://pytorch.org/get-started/locally/), then install the remaining dependencies:

```bash
git clone https://github.com/Yunfan-Zhang/AsymOOD.git
cd AsymOOD
python -m pip install -r requirements.txt
```

Run the commands below from this source checkout, which includes the configuration presets and dataset lists. CUDA is the default training device; `--device cpu` is available for small checks. Multi-GPU training is intended for Linux with NCCL.

## Dataset Preparation

Obtain the images separately and retain the benchmark splits. See the [PASCL data preparation instructions](https://github.com/amazon-science/long-tailed-ood-detection#dataset-preparation) and the [SC-OOD benchmark](https://github.com/Jingkang50/ICCV21_SCOOD).

### CIFAR-LT

```text
<data-root>/
  cifar-10-batches-py/
  cifar-100-python/
  Tiny_Images_Dataset/
    300K_random_images.npy
  SCOOD/
    data/
      images/
      imglist/
        benchmark_cifar10/
          test_cifar100.txt
          test_tin.txt
          test_lsun.txt
          test_svhn.txt
          test_texture.txt
          test_places365.txt
        benchmark_cifar100/
          test_cifar10.txt
          test_tin.txt
          test_lsun.txt
          test_svhn.txt
          test_texture.txt
          test_places365.txt
```

CIFAR files must already be downloaded; training does not download them automatically. The loader constructs an exponential long-tailed training split, keeping the first examples of each class in the dataset's original order. `data.imbalance_ratio: 0.01` means **minimum/maximum class size**, corresponding to the paper's imbalance factor of **100**. The test split remains balanced.

The auxiliary array is the **300K TinyImages subset**, not the full 80M dataset. PASCL uses its first 30,000 images; COCL uses up to 300,000. The limit is applied before the training loader shuffles samples.

Evaluation requires all six SC-OOD lists for the selected ID dataset. Samples with `sc_label >= 0` are included in the ID score pool; samples with `sc_label < 0` form the OOD score pool.

### ImageNet-LT

```text
<data-root>/
  train/<wnid>/*.JPEG
  val/<wnid>/*.JPEG
  ImageNet-Extra/<wnid>/*.JPEG
  ImageNet-1k-OOD/<wnid>/*.JPEG
```

The four lists in [metadata/](metadata/) define the ID train/validation split, auxiliary data, and OOD test data. Their paths are relative to the corresponding image root. Some validation-list entries point into `train/`, so preserve the list paths rather than moving images by split name. The lists are required resources, not image data.

Set alternative locations through a YAML override:

```yaml
data_root: /datasets
data:
  imagenet_root: ImageNet
  aux_root: ImageNet-Extra
  ood_root: ImageNet-1k-OOD
```

Relative resource paths are resolved under `data_root`; absolute paths are also accepted. CIFAR equivalents are `data.cifar_root`, `data.aux_root` (directory containing the array or `Tiny_Images_Dataset/`), and `data.scood_root` (directory containing `data/`).

## Training

### CIFAR-10-LT / CIFAR-100-LT

```bash
python train.py --base-method pascl --dataset cifar100 --data-root /datasets --run-name pascl-cifar100
python train.py --base-method cocl --dataset cifar100 --data-root /datasets --run-name cocl-cifar100
```

Replace `cifar100` with `cifar10` for CIFAR-10-LT. Each command loads its matching preset automatically.

PASCL runs **both stages**: joint ID/OOD training, followed by ID-only fine-tuning of batch-normalization layers and the classifier. Stage 2 uses EDFT when enabled and has no OOD/EHNO branch. COCL uses a single training stage.

### ImageNet-LT

```bash
torchrun --standalone --nproc-per-node=4 train.py --base-method pascl --dataset imagenet --data-root /datasets --run-name pascl-imagenet
torchrun --standalone --nproc-per-node=4 train.py --base-method cocl --dataset imagenet --data-root /datasets --run-name cocl-imagenet
```

Batch sizes in the presets are **global**, divided equally among processes, and must be divisible by the process count. Workers are allocated as `ceil(workers / world_size)` per process.

### Resume and Outputs

```bash
python train.py --resume runs/pascl/cifar100/pascl-cifar100
```

Resume uses the saved configuration and latest epoch checkpoint, including optimizer, scheduler, and RNG state. Keep the original method, data split, and training settings; start a new run to change them. Use the same process count and device setup for reproducible distributed continuation.

Runs are written to `runs/<base-method>/<dataset>/<run-name>/`, or under `--output-root`. Each contains `config.yaml`, `manifest.json`, and per-stage `latest.pt`, `best.pt`, and `metrics.jsonl`. A timestamp is used when `--run-name` is omitted. Only load checkpoints from trusted sources: training checkpoints include pickled optimizer/RNG state.

## Parameter Settings

### AsymOOD Parameters

| YAML key | PASCL | COCL | Meaning |
| --- | ---: | ---: | --- |
| `asymood.ehno_radius` | 0.01 | 10.0 | EHNO feature-space L2 step length |
| `asymood.ehno_temperature` | 1.0 | 1.0 | Temperature of the head-logit log-sum-exp |
| `asymood.edft_radius` | 0.1 | 0.01 | Maximum L2 perturbation norm for each tail feature |
| `asymood.edft_steps` | 10 | 10 | Number of projected ascent steps |
| `asymood.edft_step_size` | 0.01 | 0.01 | Normalized ascent step length |
| `auxiliary_samples` | 30,000 | 300,000 | Maximum auxiliary training samples |

The two radius pairs follow the paper's OE-based and outlier-class-learning settings. These are **feature-space** radii, not pixel perturbation budgets. Start with the preset matching the base method; tune on a held-out validation protocol rather than the OOD test sets.

EHNO uses one ascent step. EDFT starts immediately, with no warm-up. CIFAR classes are frequency-ranked into 40% head, 20% medium, and 40% tail groups. ImageNet-LT uses training counts `>100`, `20-100`, and `<20`.

### Training Presets

| Base method | Dataset | Backbone | Epochs | Optimizer / initial LR | ID / OOD batch |
| --- | --- | --- | --- | --- | --- |
| PASCL | CIFAR-10/100-LT | ResNet-18 | 200 + 10 | Adam / 0.001; stage 2: 0.0005 | 256 / 256; stage 2: 128 / none |
| PASCL | ImageNet-LT | ResNet-50 | 100 + 3 | SGD / 0.1; stage 2: 0.01 | 256 / 256; stage 2: 128 / none |
| COCL | CIFAR-10/100-LT | ResNet-18 | 100 | Adam / 0.001 | 128 / 256 |
| COCL | ImageNet-LT | ResNet-50 | 100 | SGD / 0.1 | 256 / 256 |

All backbones are initialized without pretrained weights. CIFAR uses the 3x3, stride-1 ResNet stem without max pooling. CIFAR inputs are normalized for COCL; PASCL uses tensors without channel normalization. Both ImageNet backends use ImageNet normalization.

PASCL's `loss.ood_weight` is 0.5. Its `loss.contrastive_weight` / `loss.temperature` are 0.1 / 0.07 for CIFAR-10 and ImageNet, and 0.02 / 0.2 for CIFAR-100. Stage-2 `logit_tau` is 1.0. COCL's `loss.ocl_weight` / `prototype_weight` / `debias_weight` are 0.05 / 0.05 / 0.1 on CIFAR and 0.02 / 0.01 / 0.01 on ImageNet. These loss temperatures are separate from `asymood.ehno_temperature`.

The [six YAML presets](configs/) contain the complete optimizer, scheduler, weight-decay, loss, and batch settings. The default seed is 25.

### Overrides and Ablations

For a radius-only change:

```bash
python train.py --base-method pascl --dataset cifar100 --data-root /datasets --ehno-radius 0.01 --edft-radius 0.1
```

For other changes, create a YAML override such as:

```yaml
seed: 25
workers: 4
asymood:
  ehno_radius: 0.01
  ehno_temperature: 1.0
  edft_radius: 0.1
  edft_steps: 10
  edft_step_size: 0.01
```

Pass it with `--config custom.yaml`. Resolution order is **preset < YAML override < explicit CLI options**.

| `--components` | Training variant |
| --- | --- |
| `all` (default) | EHNO + EDFT |
| `ehno` | EHNO only |
| `edft` | EDFT only |
| `none` | Base method without either perturbation |

```bash
python train.py --base-method pascl --dataset cifar100 --data-root /datasets --components ehno
python train.py --base-method pascl --dataset cifar100 --data-root /datasets --components edft
python train.py --base-method pascl --dataset cifar100 --data-root /datasets --components none
```

Use `--components` for ablations. Setting the EHNO radius to zero still retains the selected-sample weighting, so it is not equivalent to disabling EHNO.

## Evaluation

```bash
python evaluate.py --run-dir runs/pascl/cifar100/pascl-cifar100
python evaluate.py --run-dir runs/cocl/cifar100/cocl-cifar100
```

Evaluation uses **latest-epoch checkpoints**: PASCL stage 1 for OOD detection and stage 2 for ID accuracy; COCL's single stage for both. `best.pt` tracks ID validation accuracy for inspection but is not the default evaluation checkpoint.

- PASCL score: negative maximum softmax probability over the ID classes.
- COCL score: softmax probability of the extra outlier class.
- Larger scores mean more OOD-like inputs.
- **FPR@95** is the fraction of OOD samples accepted as ID at the first empirical threshold accepting at least 95% of ID samples.
- Overall accuracy is sample-averaged; head/medium/tail accuracy is averaged over classes within each group.

Results are printed and saved to `evaluation.json`: `accuracy`, per-dataset `ood` metrics, and their unweighted `ood_mean`. AUROC, AUPR-In, AUPR-Out, FPR@95, and accuracies are stored on a **0-1 scale**. Multiply by 100 for percentages.

See [CHANGELOG.md](CHANGELOG.md) for release corrections, including the FPR@95 convention. The test suite validates implementation behavior; reproducing the paper tables requires full benchmark training and evaluation.

## Code and Tests

| Location | Purpose |
| --- | --- |
| [asymood/perturbations.py](asymood/perturbations.py) | EHNO and EDFT |
| [asymood/trainers/](asymood/trainers/) | PASCL and COCL training objectives |
| [asymood/models/](asymood/models/) | Backbones, classifiers, projection heads, and prototypes |
| [asymood/data/](asymood/data/) | Long-tailed splits and benchmark loaders |
| [asymood/metrics.py](asymood/metrics.py) | OOD metrics and grouped accuracy |
| [configs/](configs/) | Reproducible parameter presets |
| [tests/](tests/) | Perturbation, data, checkpoint, and workflow checks |

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

## Acknowledgments and License

We thank the authors of [PASCL](https://github.com/amazon-science/long-tailed-ood-detection), [COCL](https://github.com/mala-lab/COCL), [Outlier Exposure](https://github.com/hendrycks/outlier-exposure), and [SupContrast](https://github.com/HobbitLong/SupContrast). Please also cite the base methods relevant to your experiments.

The code is distributed under [Apache-2.0](LICENSE), with third-party notices in [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Dataset images are not included and remain subject to their providers' terms.

## Citation

If you find this code or our method helpful for your research, please cite our AAAI 2027 paper:

```bibtex
@inproceedings{zhang2027asymood,
  title     = {Asymmetric Perturbation for Long-Tailed Out-of-Distribution Detection},
  author    = {Zhang, Yunfan and Cheung, Yiu-ming and Peng, Yufei and Zhao, Mingjie},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

The same entry is available in [CITATION.bib](CITATION.bib); [CITATION.cff](CITATION.cff) enables GitHub's citation menu. Volume, issue, pages, and DOI can be added when the final proceedings record is available.
