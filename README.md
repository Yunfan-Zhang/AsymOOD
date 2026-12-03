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

The public release corrects the supplement's FPR@95 direction to use **ID recall**, as defined above. Re-evaluate existing checkpoints before comparing FPR@95 values from the two versions. Core perturbation equations and training presets are unchanged. The publication tables have not been regenerated as part of this source cleanup.

## Code Structure

| Location | Purpose |
| --- | --- |
| [asymood/perturbations.py](asymood/perturbations.py) | EHNO and EDFT |
| [asymood/trainers/](asymood/trainers/) | PASCL and COCL training objectives |
| [asymood/models/](asymood/models/) | Backbones, classifiers, projection heads, and prototypes |
| [asymood/data/](asymood/data/) | Long-tailed splits and benchmark loaders |
| [asymood/metrics.py](asymood/metrics.py) | OOD metrics and grouped accuracy |
| [configs/](configs/) | Reproducible parameter presets |

## Acknowledgments and License

We thank the authors of [PASCL](https://github.com/amazon-science/long-tailed-ood-detection), [COCL](https://github.com/mala-lab/COCL), [Outlier Exposure](https://github.com/hendrycks/outlier-exposure), and [SupContrast](https://github.com/HobbitLong/SupContrast). Please also cite the base methods relevant to your experiments.

The code is distributed under Apache-2.0. Required license text and third-party notices are retained below. Dataset images are not included and remain subject to their providers' terms.


<details>
<summary>License and third-party notices</summary>

The PASCL and COCL backends follow their Apache-2.0 implementations.
The supervised contrastive formulation follows SupContrast (BSD-2-Clause).
Runtime dependencies are installed separately and retain their own licenses.
The public release reorganizes these backends and adds EHNO/EDFT; the release
also corrects evaluation, CUDA RNG restoration, and resume/validation handling.

```text
AsymOOD
Copyright 2026 AsymOOD contributors

This product includes software developed for PASCL.
Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

This product includes an independently organized COCL training backend derived
from the objectives and public implementation distributed under Apache-2.0.

The supervised contrastive loss follows SupContrast, which is distributed under
the BSD 2-Clause License.
```

### Apache License 2.0

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

### SupContrast: BSD 2-Clause License

```text
Copyright (c) 2020, Yonglong Tian
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

</details>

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

Volume, issue, pages, and DOI can be added when the final proceedings record is available.
