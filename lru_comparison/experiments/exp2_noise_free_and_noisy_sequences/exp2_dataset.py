import typing

import numpy as np
import torch
from torch.utils.data import Dataset


class NoiseFreeAndNoisySequencesDataset(Dataset):
    def __init__(
        self,
        task_type: typing.Literal["a", "b", "c"],
        n_samples=1000,
        lag=100,
        lag_max=None,
        n_distractors=10,
    ):
        """
        Params:
            task_type: version of the experiment (a, b, or c)
            lag: sequence length (for version c it is lag_min)
            lag_max: maximal sequence length (only for version c)
            n_distractors: noise vocab size
        """
        self.samples = []

        if task_type == "a" or task_type == "b":
            X, Y, DISTRACTOR_START = 0, 1, 2
        else:
            _, B, E, X, Y, DISTRACTOR_START = 0, 1, 2, 3, 4, 5

        a_min = DISTRACTOR_START
        a_max = DISTRACTOR_START + n_distractors
        self.vocab_size = a_max

        if task_type == "a":
            fixed_noise = np.random.randint(a_min, a_max, size=lag)
            for _ in range(n_samples):
                to_memorize = np.random.choice([X, Y])
                x = np.concatenate([[to_memorize], fixed_noise, [to_memorize]])
                self.samples.append((x[:-1], x[1:]))
        else:
            for _ in range(n_samples):
                to_memorize = np.random.choice([X, Y])

                if task_type == "b":
                    seq_middle = np.random.randint(a_min, a_max, size=lag)
                    x = np.concatenate([[to_memorize], seq_middle, [to_memorize]])
                    self.samples.append((x[:-1], x[1:]))
                elif task_type == "c":
                    mandatory_distractors = np.random.randint(a_min, a_max, size=lag)

                    extra_distractors = []
                    while True:
                        if np.random.random() < 0.1:
                            break
                        else:
                            extra_distractors.append(np.random.randint(a_min, a_max))

                    seq = np.concatenate(
                        [
                            [B, to_memorize],  # type: ignore
                            mandatory_distractors,
                            extra_distractors,
                            [E],  # type: ignore
                        ]
                    )
                    self.samples.append((seq, [to_memorize]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)
