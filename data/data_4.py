import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import numpy as np

class DynamicAddingDataset(Dataset):
    def __init__(self, num_samples, min_T, max_T):
        self.num_samples = num_samples
        self.min_T = min_T
        self.max_T = max_T

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        T = np.random.randint(self.min_T, self.max_T)
        seq_len = np.random.randint(T, T + max(1, T // 10))
        
        values = np.random.uniform(-1, 1, seq_len)
        markers = np.zeros(seq_len)
        
        markers[0], markers[-1] = -1, -1 
        
        idx1 = np.random.randint(1, 11)
        markers[idx1] = 1
        possible_idx2 = [i for i in range(1, T // 2) if i != idx1]
        idx2 = np.random.choice(possible_idx2)
        markers[idx2] = 1
        
        x = np.stack([values, markers], axis=1).astype(np.float32)
        y = np.array([(values[idx1] + values[idx2]) / 4.0 + 0.5], dtype=np.float32)
        
        return torch.from_numpy(x), torch.from_numpy(y)

def get_adding_problem_loader(n_examples, batch_size=32, min_T=100, max_T=500):
    dataset = DynamicAddingDataset(n_examples, min_T, max_T)
    
    return DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True,
        collate_fn=lambda b: (
            pad_sequence([item[0] for item in b], batch_first=True, padding_value=0.0),
            torch.stack([item[1] for item in b]),
            torch.tensor([len(item[0]) for item in b], dtype=torch.long)
        )
    )