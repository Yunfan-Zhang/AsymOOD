"""Losses used by the supported training backends.

SupContrast: BSD 2-Clause License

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
"""

import torch
import torch.nn.functional as F


# This formulation follows SupContrast, distributed under the BSD 2-Clause
# License. Attribution and license text are retained in the module docstring.
def tail_ood_contrastive_loss(
    id_features: torch.Tensor,
    ood_features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if id_features.ndim != 3 or id_features.shape[1] < 2:
        raise ValueError("ID contrastive features must have shape [batch, views, dimension]")
    if ood_features.ndim != 2 or id_features.shape[2] != ood_features.shape[1]:
        raise ValueError("OOD contrastive features have an incompatible shape")
    if labels.ndim != 1 or labels.numel() != id_features.shape[0]:
        raise ValueError("contrastive labels do not match ID features")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if id_features.shape[0] == 0:
        return id_features.sum() + ood_features.sum() * 0.0

    id_features = F.normalize(id_features, dim=-1)
    ood_features = F.normalize(ood_features, dim=-1)
    _, num_views, _ = id_features.shape
    anchors = torch.cat(torch.unbind(id_features, dim=1), dim=0)
    contrasts = torch.cat([anchors, ood_features], dim=0)
    anchor_labels = labels.repeat(num_views)
    logits = anchors @ contrasts.t() / temperature

    self_mask = torch.zeros_like(logits, dtype=torch.bool)
    diagonal = torch.arange(anchors.shape[0], device=anchors.device)
    self_mask[diagonal, diagonal] = True
    logits = logits.masked_fill(self_mask, -torch.inf)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)

    positives = anchor_labels[:, None].eq(anchor_labels[None, :])
    positives = torch.cat(
        [positives, torch.zeros(anchors.shape[0], ood_features.shape[0], dtype=torch.bool, device=anchors.device)],
        dim=1,
    )
    positives &= ~self_mask
    positive_count = positives.sum(dim=1)
    if torch.any(positive_count == 0):
        raise RuntimeError("each contrastive anchor must have a positive view")
    per_anchor = -(log_prob.masked_fill(~positives, 0.0).sum(dim=1) / positive_count)
    if class_weights is not None:
        weights = torch.as_tensor(class_weights, device=per_anchor.device, dtype=per_anchor.dtype)
        per_anchor = per_anchor * weights[anchor_labels]
    return per_anchor.mean()


def outlier_exposure_loss(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("OE logits must have shape [batch, classes]")
    return -F.log_softmax(logits, dim=1).mean()


def logit_adjusted_logits(logits: torch.Tensor, class_counts: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    counts = torch.as_tensor(class_counts, device=logits.device, dtype=logits.dtype)
    if counts.ndim != 1 or counts.numel() != logits.shape[1] or torch.any(counts <= 0):
        raise ValueError("class counts must be positive and match the classifier")
    return logits + float(tau) * (counts / counts.sum()).log().unsqueeze(0)
