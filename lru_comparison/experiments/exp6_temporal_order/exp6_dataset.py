import itertools
import typing

import numpy as np
import torch
from torch.utils.data import Dataset


class TemporalOrderProblemDataset(Dataset):
    def __init__(self, task_type: typing.Literal["a", "b"] = "a", n_samples=1000):
        self.data = []
        self.task_type = task_type

        if task_type == "a":
            self.time_ranges = [(10, 21), (50, 61)]
            num_relevant_symbols = 2
        elif task_type == "b":
            self.time_ranges = [(10, 21), (33, 44), (66, 77)]
            num_relevant_symbols = 3
        else:
            raise ValueError("Task type must be 'a' or 'b'")

        input_symbols = ["a", "b", "c", "d", "E", "B", "X", "Y"]
        self.one_sample_size = len(input_symbols)
        char2idx_int = {char: idx for idx, char in enumerate(input_symbols)}

        possible_symbols = ["X", "Y"]
        combinations = list(itertools.product(possible_symbols, repeat=num_relevant_symbols))
        self.target_size = len(combinations)
        class_mapping = {
            comb: self._transform_to_one_hot(indx, self.target_size)
            for indx, comb in enumerate(combinations)
        }

        for _ in range(n_samples):
            seq_len = np.random.randint(100, 111)

            seq_matrix = np.zeros((seq_len, len(input_symbols)), dtype=np.float32)
            noise_indices = np.random.randint(0, 4, size=seq_len - 2)
            seq_matrix[np.arange(1, seq_len - 1), noise_indices] = 1

            seq_matrix[0, char2idx_int["E"]] = 1
            seq_matrix[-1, char2idx_int["B"]] = 1

            current_sequence_symbols = []
            for start_range, end_range in self.time_ranges:
                t = np.random.randint(start_range, end_range)
                symbol = np.random.choice(possible_symbols)

                current_sequence_symbols.append(symbol)

                seq_matrix[t] = 0
                seq_matrix[t, char2idx_int[symbol]] = 1

            target_vector = class_mapping[tuple(current_sequence_symbols)]

            x_tensor = torch.tensor(seq_matrix, dtype=torch.float32)
            y_tensor = torch.tensor(target_vector, dtype=torch.float32)

            self.data.append((x_tensor, y_tensor))

    def _transform_to_one_hot(self, indx, max_indx):
        x = np.zeros(max_indx, dtype=np.float32)
        x[indx] = 1
        return x

    def __getitem__(self, idx):
        return self.data[idx]

    def __len__(self):
        return len(self.data)
