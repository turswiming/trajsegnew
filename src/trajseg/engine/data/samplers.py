"""Cache-friendly DataLoader samplers for multi-file HDF5 datasets."""

from __future__ import annotations

import random
from collections import OrderedDict
from collections.abc import Iterator, Sequence

from torch.utils.data import Sampler


class FileGroupedShuffleSampler(Sampler[int]):
    """Shuffles `.h5` file order per epoch and shuffles frames within small file groups.

    Prevents random-access cache thrashing when reading hundreds of large `.h5` files
    over networked/FUSE filesystems (such as Google Drive FUSE on Colab).
    """

    def __init__(
        self,
        items: Sequence[tuple[str, str]],
        group_size: int = 4,
        seed: int = 42,
    ) -> None:
        self.group_size = max(1, int(group_size))
        self.seed = int(seed)
        self._epoch = 0
        self._length = len(items)

        file_to_indices: OrderedDict[str, list[int]] = OrderedDict()
        for idx, (file_path, _key) in enumerate(items):
            file_to_indices.setdefault(file_path, []).append(idx)
        self._file_groups: list[list[int]] = list(file_to_indices.values())

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1

        file_order = list(range(len(self._file_groups)))
        rng.shuffle(file_order)

        indices: list[int] = []
        for start in range(0, len(file_order), self.group_size):
            chunk: list[int] = []
            for file_idx in file_order[start : start + self.group_size]:
                chunk.extend(self._file_groups[file_idx])
            rng.shuffle(chunk)
            indices.extend(chunk)
        return iter(indices)
