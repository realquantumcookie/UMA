"""Per-dataset weighted sampling over a concatenation of datasets."""
from typing import Iterator, Optional, Sequence

import torch
from torch.utils.data import Sampler

__all__ = [
    "dataset_sample_weights",
    "DatasetWeightedRandomSampler",
]


def dataset_sample_weights(
    lengths : Sequence[int],
    weights : Sequence[float],
) -> torch.Tensor:
    """Per-sample weights for datasets concatenated in order (``CombinedBatch``).

    Every sample of dataset ``i`` gets ``weights[i] / lengths[i]``, so dataset
    ``i`` receives a ``weights[i] / sum(weights)`` share of the draws whatever
    its size.
    """
    if len(lengths) != len(weights):
        raise ValueError(f"Got {len(lengths)} dataset lengths but {len(weights)} weights")
    if len(lengths) == 0:
        raise ValueError("At least one dataset is required")
    parts = []
    for i, (length, weight) in enumerate(zip(lengths, weights)):
        length, weight = int(length), float(weight)
        if length <= 0:
            raise ValueError(f"Dataset {i} is empty")
        if not weight >= 0.0 or weight == float("inf"):
            raise ValueError(f"Dataset {i} has an invalid sample_weight {weight}")
        parts.append(torch.full((length,), weight / length, dtype=torch.float64))
    sample_weights = torch.cat(parts)
    if not float(sample_weights.sum()) > 0.0:
        raise ValueError("All dataset sample weights are zero")
    return sample_weights


class DatasetWeightedRandomSampler(Sampler[int]):
    """Weighted sampling with replacement, identical on every rank.

    Unlike ``torch.utils.data.WeightedRandomSampler``, the generator is not
    an attribute: every epoch draws from a fresh generator seeded with
    ``seed + epoch``. Accelerate shards the sampled index sequence across
    ranks (``BatchSamplerShard``), which requires the same sequence on every
    rank; the per-rank global RNG (``set_seed(..., device_specific=True)``)
    must therefore not be used. Accelerate's dataloader calls ``set_epoch``
    before each iteration; the training loop sets the epoch explicitly so a
    resumed run continues with that epoch's sequence.
    """

    def __init__(
        self,
        weights : torch.Tensor,
        num_samples : Optional[int] = None,
        seed : int = 0,
    ):
        weights = torch.as_tensor(weights, dtype=torch.float64)
        if weights.ndim != 1 or weights.numel() == 0:
            raise ValueError(f"weights must be a non-empty 1D tensor, got shape {tuple(weights.shape)}")
        if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
            raise ValueError("weights must be finite and non-negative")
        self._cdf = torch.cumsum(weights, dim=0)
        if not float(self._cdf[-1]) > 0.0:
            raise ValueError("weights must not all be zero")
        self.weights = weights
        self.num_samples = weights.numel() if num_samples is None else int(num_samples)
        if self.num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {self.num_samples}")
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch : int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        # Inverse-CDF sampling (no category limit, unlike torch.multinomial).
        u = torch.rand(self.num_samples, dtype=torch.float64, generator=generator) * self._cdf[-1]
        indices = torch.searchsorted(self._cdf, u, right=True)
        indices.clamp_(max=self.weights.numel() - 1)
        yield from indices.tolist()
