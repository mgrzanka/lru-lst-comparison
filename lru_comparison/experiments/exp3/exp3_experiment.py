import typing

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, random_split

from lru_comparison.experiments.exp3.exp3_dataset import (
    NoiseMemorySequencesDataset,
)
from lru_comparison.modeling.evaluate import evaluate
from lru_comparison.modeling.lru_model import LRU
from lru_comparison.modeling.lstm_model import LSTM
from lru_comparison.modeling.train import train
import wandb

class NoiseMemorySeqExp:
    def __init__(
        self,
        type: typing.Literal["a", "b", "c"],
        lr,
        batch_size,
        hidden_size,
        lag,
        lstm_gate
    ) -> None:
        dataset = NoiseMemorySequencesDataset(
            task_type=type, lag=lag, n_samples=2000, n=1
        )
        train_size = int(0.75 * len(dataset))
        val_size = len(dataset) - train_size
        self.train_dataset, self.val_dataset = random_split(dataset, [train_size, val_size])
        
        self.test_dataset = NoiseMemorySequencesDataset(
            task_type=type, lag=lag, n_samples=1000, n=1
        )

        collate = self._pad_collate_fn
        output_size = 1
        self.only_last_timestop_error = True
        self.PAD = 0.0

        self.error_threshold = 0.1 if type == "c" else 0.2

        self.for_loss_transformations = None
        if type == "c":
            self.for_loss_transformations = lambda t: t[:, 0:1]

        self.train_loader = DataLoader(
            self.train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate
        )
        self.val_loader = DataLoader(
            self.val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate
        )
        self.test_loader = DataLoader(
            self.test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate
        )

        self.loss_func = torch.nn.MSELoss()

        lstm = LSTM(
            hidden_size=hidden_size,
            output_size=output_size,
            input_size=1,
            num_layers=1,
        )

        self.initialize_forget_gate_bias(lstm, value=lstm_gate)

        lru = LRU(
            hidden_size=hidden_size,
            output_size=output_size,
            input_size=1,
        )
        lstm_optimizer = torch.optim.Adam(lstm.parameters(), lr=lr)
        lru_optimizer = torch.optim.Adam(lru.parameters(), lr=lr)

        self.models = {
            "lstm": {
                "model": lstm,
                "optimizer": lstm_optimizer,
                "model_type": "lstm-many-to-one",
            },
            "lru": {
                "model": lru, 
                "optimizer": lru_optimizer, 
                "model_type": "lru"
            },
        }



    

    def run_experiment(self):
        num_epochs = wandb.config.get("epochs", 200) if wandb.run is not None else 200

        for model_name, model_data in self.models.items():
            print(f"TRAINING {model_name.upper()}")
            train(
                model=model_data["model"],
                train_data_loader=self.train_loader,
                val_data_loader=self.val_loader,
                optimizer=model_data["optimizer"],
                criterion=self.loss_func,
                num_epochs=num_epochs,
                model_type=model_data["model_type"],
                classification_evaluation_func=self._regression_threshold_eval,
                only_last_timestep_error=self.only_last_timestop_error,
                PAD=None,
                model_name=model_name,
                for_loss_transformations=self.for_loss_transformations,
            )
            print(f"EVALUATING {model_name.upper()}")
            evaluate(
                model=model_data["model"],
                val_data_loader=self.test_loader,
                criterion=self.loss_func,
                model_type=model_data["model_type"],
                classification_evaluation_func=self._regression_threshold_eval,
                only_last_timestep_error=self.only_last_timestop_error,
                PAD=None,
                model_name=model_name,
                for_loss_transformations=self.for_loss_transformations,
            )
        
    def _regression_threshold_eval(self, preds, targets):
        # last_preds = preds[:, -1] if preds.dim() == 3 else preds
        if preds.dim() == 3:
            last_preds = preds[:, -1, 0]
        else:
            last_preds = preds.squeeze(-1)

        # targets_flat = targets.squeeze(-1)
        if targets.dim() == 2 and targets.size(1) == 2:
            clean_targets = targets[:, 1]
        else:
            clean_targets = targets.squeeze(-1)

        abs_error = torch.abs(last_preds - clean_targets)
        correct = (abs_error < self.error_threshold).sum().item()
        total = targets.size(0)

        return correct, total

    def _pad_collate_fn(self, batch):
        inputs, targets = zip(*batch)
        inputs_padded = pad_sequence(inputs, batch_first=True, padding_value=0.0)
        return inputs_padded, torch.stack(targets)
    
    def initialize_forget_gate_bias(model: LSTM, value: float = 1.0):
        for name, param in model.lstm.named_parameters():
            if "bias" in name:
                n = param.size(0)
                start, end = n // 4, n // 2
                
                with torch.no_grad():
                    param[start:end].fill_(value)
        print(f"Zainicjalizowano biasy bramki zapominania wartością: {value}")