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

Python **3.11 is recommended** (source requires 3.10+). The implementation was checked with Python 3.11, PyTorch 2.8.0, and torchvision 0.23.0. Install a compatible PyTorch/torchvision pair for your hardware using the [official PyTorch instructions](https://pytorch.org/get-started/locally/), then install the remaining dependencies:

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

The feature-space L2 perturbation radii depend on the base method:

| Parameter | PASCL | COCL |
| --- | ---: | ---: |
| `asymood.ehno_radius` | 0.01 | 10.0 |
| `asymood.edft_radius` | 0.1 | 0.01 |

Both use 10 EDFT steps with step size 0.01 and EHNO temperature 1.0. Set the radii with `--ehno-radius` and `--edft-radius`; other settings are provided in [configs/](configs/).

## Evaluation

```bash
python evaluate.py --run-dir runs/pascl/cifar100/pascl-cifar100
python evaluate.py --run-dir runs/cocl/cifar100/cocl-cifar100
```

Evaluation uses the latest checkpoints: PASCL stage 1 for OOD detection and stage 2 for ID accuracy; COCL uses its single stage. Results are saved to `evaluation.json` on a 0-1 scale. FPR@95 is measured at 95% ID recall.

## Code Structure

| Location | Purpose |
| --- | --- |
| [asymood/perturbations.py](asymood/perturbations.py) | EHNO and EDFT |
| [asymood/trainers/](asymood/trainers/) | PASCL and COCL training objectives |
| [asymood/models/](asymood/models/) | Backbones, classifiers, projection heads, and prototypes |
| [asymood/data/](asymood/data/) | Long-tailed splits and benchmark loaders |
| [asymood/metrics.py](asymood/metrics.py) | OOD metrics and grouped accuracy |
| [configs/](configs/) | Reproducible parameter presets |

## Acknowledgments

We thank the authors of [PASCL](https://github.com/amazon-science/long-tailed-ood-detection), [COCL](https://github.com/mala-lab/COCL), [Outlier Exposure](https://github.com/hendrycks/outlier-exposure), and [SupContrast](https://github.com/HobbitLong/SupContrast).

Released under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). License text and third-party notices are retained in the source headers.

## Citation

If you find this code or our method helpful for your research, please cite our AAAI 2027 paper:

```bibtex
@inproceedings{zhang2027asymood,
  title     = {Asymmetric Perturbation for Long-Tailed Out-of-Distribution Detection},
  author    = {Zhang, Yunfan and Cheung, Yiu-ming and Peng, Yufei and Zhao, Mingjie},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  pages     = {1--9},
  year      = {2027}
}
```
