import typing

import numpy as np
import torch
from torch.utils.data import Dataset

class NoiseMemorySequencesDataset(Dataset):
    def __init__(self, task_type=typing.Literal["a", "b", "c"], lag=100, n_samples=1000):
        self.samples = []

        for _ in range(n_samples):
            cls = np.random.choice([0, 1])
            val = 1.0 if cls == 0 else -1.0

            seq_len = np.random.randint(lag, lag + lag // 10)

            x = np.random.normal(0, np.sqrt(0.2), size=(seq_len, 1)).astype(np.float32)
            x[0, 0] = val

            if task_type == "c":
                target = 0.2 if cls == 0 else 0.8
            else: 
                target = 1.0 if cls == 0 else 0.0

            self.samples.append((
                torch.tensor(x), 
                torch.tensor([target], dtype=torch.float32)
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]