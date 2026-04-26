from __future__ import annotations

from torch.utils.data import Dataset


class EncodedRecDataset(Dataset):
    def __init__(self, encoded_samples: list[dict]) -> None:
        self.encoded_samples = encoded_samples

    def __len__(self) -> int:
        return len(self.encoded_samples)

    def __getitem__(self, index: int) -> dict:
        return self.encoded_samples[index]
