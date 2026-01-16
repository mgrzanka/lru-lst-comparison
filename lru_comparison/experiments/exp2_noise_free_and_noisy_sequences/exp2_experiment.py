import typing

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, random_split
import wandb
import wandb

from lru_comparison.experiments.exp2_noise_free_and_noisy_sequences.exp2_dataset import (
    NoiseFreeAndNoisySequencesDataset,
)
from lru_comparison.modeling.evaluate import evaluate
from lru_comparison.modeling.lru_model import LRU
from lru_comparison.modeling.lstm_model import LSTM
from lru_comparison.modeling.train import train
from lru_comparison.utils import get_generator


class NoiseFreeNoisySeqExp:
    def __init__(
        self,
        type: typing.Literal["a", "b", "c"],
        lr,
        batch_size,
        emb_dim,
        hidden_size,
        lag,
        n_distractors,
        seed: int = 42,
    ) -> None:
        dataset = NoiseFreeAndNoisySequencesDataset(
            task_type=type, n_samples=1500, lag=lag, n_distractors=n_distractors
        )
        train_size = int(0.75 * len(dataset))
        val_size = len(dataset) - train_size

        generator = get_generator(seed)
        self.train_dataset, self.val_dataset = random_split(
            dataset, [train_size, val_size], generator=generator
        )
        self.test_dataset = NoiseFreeAndNoisySequencesDataset(
            task_type=type, n_samples=1000, lag=lag, n_distractors=n_distractors
        )

        if type == "c":
            collate = self._pad_collate_fn
            output_size = 2
            self.only_last_timestep_error = True
            self.PAD = 0
            self.for_loss_transformations = lambda targets: (targets == 4).long()
        else:
            collate = None
            output_size = dataset.vocab_size
            self.only_last_timestep_error = False
            self.PAD = None
            self.for_loss_transformations = None

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate,
            generator=generator,
        )
        self.val_loader = DataLoader(
            self.val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate
        )
        self.test_loader = DataLoader(
            self.test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate
        )
        self.loss_func = torch.nn.CrossEntropyLoss(ignore_index=-100)

        lstm = LSTM(
            hidden_size=hidden_size,
            output_size=output_size,
            vocab_size=dataset.vocab_size,
            emb_dim=emb_dim,
            num_layers=2,
        )
        lru = LRU(
            hidden_size=hidden_size,
            output_size=output_size,
            vocab_size=dataset.vocab_size,
            emb_dim=emb_dim,
        )
        lstm_optimizer = torch.optim.Adam(lstm.parameters(), lr=lr)
        lru_optimizer = torch.optim.Adam(lru.parameters(), lr=lr)

        self.models = {
            "lstm": {
                "model": lstm,
                "optimizer": lstm_optimizer,
                "model_type": "lstm-many-to-many",
            },
            "lru": {"model": lru, "optimizer": lru_optimizer, "model_type": "lru"},
        }

    def run_experiment(self):
        num_epochs = wandb.config.get("epochs", 600) if wandb.run is not None else 600

        for model_name, model_data in self.models.items():
            print(f"TRAINING {str(model_data['model'])}")
            train(
                model=model_data["model"],
                train_data_loader=self.train_loader,
                val_data_loader=self.val_loader,
                optimizer=model_data["optimizer"],
                criterion=self.loss_func,
                num_epochs=num_epochs,
                model_type=model_data["model_type"],
                classification_evaluation_func=self._classification_evaluation_func,
                only_last_timestep_error=self.only_last_timestep_error,
                PAD=self.PAD,
                for_loss_transformations=self.for_loss_transformations,
                model_name=model_name,
            )
            print(f"EVALUATING {str(model_data['model'])}")
            evaluate(
                model=model_data["model"],
                val_data_loader=self.test_loader,
                criterion=self.loss_func,
                model_type=model_data["model_type"],
                classification_evaluation_func=self._classification_evaluation_func,
                only_last_timestep_error=self.only_last_timestep_error,
                PAD=self.PAD,
                for_loss_transformations=self.for_loss_transformations,
                model_name=model_name,
            )

    def _classification_evaluation_func(self, preds, targets):
        correct = ((preds[:, -1] == targets[:, -1]).sum()).item()
        total = targets.shape[0]

        return correct, total

    def _pad_collate_fn(self, batch):
        inputs, targets = zip(*batch)
        inputs_padded = pad_sequence(inputs, batch_first=True, padding_value=0)  # type: ignore
        return inputs_padded, torch.stack(targets)
