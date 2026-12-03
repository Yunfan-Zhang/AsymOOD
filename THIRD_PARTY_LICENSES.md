# Third-Party Notices

This release retains the Apache-2.0 license and notices from the corresponding
pre-submission source. The source supplement omitted these files.

| Project | Use | Upstream license |
| --- | --- | --- |
| [PASCL](https://github.com/amazon-science/long-tailed-ood-detection) | Base objectives, two-stage training, dataset lists | Apache-2.0; Amazon notice retained in NOTICE |
| [COCL](https://github.com/mala-lab/COCL) | Base objectives and outlier-class learning | Apache-2.0 |
| [Outlier Exposure](https://github.com/hendrycks/outlier-exposure) | Auxiliary OOD objective | Apache-2.0 |
| [SupContrast](https://github.com/HobbitLong/SupContrast) | Supervised contrastive loss formulation | BSD-2-Clause; text below |

Runtime dependencies (PyTorch, torchvision, NumPy, scikit-learn, PyYAML, and
Pillow) are installed separately and retain their own licenses. No dataset
images or upstream pretrained weights are bundled. Dataset lists specify
benchmark membership; obtaining images is subject to each provider's terms.

The release reorganizes the supported backends into the asymood package and
adds the EHNO/EDFT feature perturbations. Public-release modifications are
listed in CHANGELOG.md. The grouped-accuracy utility computes per-class
accuracy directly rather than importing an upstream GPL metric utility.

## SupContrast: BSD 2-Clause License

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
