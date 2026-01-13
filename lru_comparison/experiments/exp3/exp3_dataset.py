import typing

import numpy as np
import torch
from torch.utils.data import Dataset

class NoiseMemorySequencesDataset(Dataset):
    def __init__(self, task_type=typing.Literal["a", "b", "c"], lag=100, n_samples=1000, n=1):
        self.samples = []
        if task_type == "c":
            self.for_loss_transformations = lambda t: t[:, 0:1]
        else:
            self.for_loss_transformations = None

        for _ in range(n_samples):
            cls = np.random.choice([0, 1])
            val = 1.0 if cls == 0 else -1.0

            seq_len = np.random.randint(lag, lag + lag // 10)

            x = np.random.normal(0, np.sqrt(0.2), size=(seq_len, 1)).astype(np.float32)
            for t in range(n):
                if task_type == "b" or task_type == "c":
                    x[t, 0] = val + np.random.normal(0, np.sqrt(0.2))
                else: 
                    x[t, 0] = val

            if task_type == "c":
                clean = 0.2 if cls == 0 else 0.8
                noisy = clean + np.random.normal(0, np.sqrt(0.1))
                target = torch.tensor([noisy, clean], dtype=torch.float32)
            else: 
                target = torch.tensor(
                    [1.0 if cls == 0 else 0.0], dtype=torch.float32
                )

            # self.samples.append((
            #     torch.tensor(x, dtype=torch.float32), 
            #     torch.tensor([target], dtype=torch.float32)
            # ))
            self.samples.append((torch.tensor(x), target))

        

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]