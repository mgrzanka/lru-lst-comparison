import typing

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, random_split
import wandb

from lru_comparison.experiments.exp6_temporal_order.exp6_dataset import (
    TemporalOrderProblemDataset,
)
from lru_comparison.modeling.evaluate import evaluate
from lru_comparison.modeling.lru_model import LRU
from lru_comparison.modeling.lstm_model import LSTM
from lru_comparison.modeling.train import train
from lru_comparison.utils import get_generator


class TemporalOrderExperiment:
    def __init__(
        self,
        task_type: typing.Literal["a", "b"],
        lr,
        batch_size,
        hidden_size,
        n_samples_train=1000,
        n_samples_test=1000,
        seed: int = 42,
    ) -> None:
        dataset = TemporalOrderProblemDataset(task_type=task_type, n_samples=n_samples_train)
        train_size = int(0.75 * len(dataset))
        val_size = len(dataset) - train_size

        generator = get_generator(seed)
        self.train_dataset, self.val_dataset = random_split(
            dataset, [train_size, val_size], generator=generator
        )

        self.test_dataset = TemporalOrderProblemDataset(
            task_type=task_type, n_samples=n_samples_test
        )

        collate = self._pad_collate_fn
        output_size = dataset.target_size
        self.only_last_timestep_error = True
        self.PAD = 0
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

        self.loss_func = torch.nn.MSELoss()

        lstm = LSTM(
            hidden_size=hidden_size,
            output_size=output_size,
            input_size=dataset.one_sample_size,
        )
        lru = LRU(
            hidden_size=hidden_size,
            output_size=output_size,
            input_size=dataset.one_sample_size,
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
        self.task_type = task_type
        self.output_size = output_size

    def run_experiment(self):
        num_epochs = wandb.config.get("epochs", 600) if wandb.run is not None else 600

        results = {}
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
                only_last_timestep_error=self.only_last_timestep_error,
                PAD=self.PAD,
                for_loss_transformations=self.for_loss_transformations,
                model_name=model_name,
            )
            print(f"EVALUATING {str(model_data['model'])}")
            all_preds, all_targets, test_loss, test_acc = evaluate(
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

            results[model_name] = {
                "preds": all_preds,
                "targets": all_targets,
                "loss": test_loss,
                "acc": test_acc,
            }

        self._create_and_log_visualizations(results)

        return results

    def _classification_evaluation_func(self, preds, targets):
        _, target_classes = torch.max(targets, dim=-1)
        correct = ((preds == target_classes).sum()).item()
        total = targets.shape[0]
        return correct, total

    def _pad_collate_fn(self, batch):
        inputs, targets = zip(*batch)
        inputs_padded = pad_sequence(inputs, batch_first=True, padding_value=0)
        return inputs_padded, torch.stack(targets)

    def _create_and_log_visualizations(self, results):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        models = ["LSTM", "LRU"]
        accuracies = [results["lstm"]["acc"], results["lru"]["acc"]]
        losses = [results["lstm"]["loss"], results["lru"]["loss"]]

        x = np.arange(len(models))
        width = 0.35

        ax1 = axes[0]
        bars1 = ax1.bar(
            x - width / 2, accuracies, width, label="Accuracy", color="#4CAF50", alpha=0.8
        )
        ax2 = ax1.twinx()
        bars2 = ax2.bar(x + width / 2, losses, width, label="Loss", color="#F44336", alpha=0.8)

        ax1.set_xlabel("Model")
        ax1.set_ylabel("Accuracy", color="#4CAF50")
        ax2.set_ylabel("Loss", color="#F44336")
        ax1.set_xticks(x)
        ax1.set_xticklabels(models)
        ax1.set_title(f"Task 6{self.task_type}: Accuracy and Loss Comparison")
        ax1.set_ylim(0, 1)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper left")
        ax2.legend(loc="upper right")

        for bar in bars1:
            height = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{height:.3f}",
                ha="center",
                va="bottom",
            )
        for bar in bars2:
            height = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{height:.3f}",
                ha="center",
                va="bottom",
            )

        cm_lstm = confusion_matrix(results["lstm"]["targets"], results["lstm"]["preds"])
        sns.heatmap(
            cm_lstm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=axes[1],
            cbar_kws={"label": "Count"},
            annot_kws={"size": 8} if self.output_size > 4 else {},
        )
        axes[1].set_title("LSTM Confusion Matrix")
        axes[1].set_xlabel("Predicted")
        axes[1].set_ylabel("True")

        cm_lru = confusion_matrix(results["lru"]["targets"], results["lru"]["preds"])
        sns.heatmap(
            cm_lru,
            annot=True,
            fmt="d",
            cmap="Oranges",
            ax=axes[2],
            cbar_kws={"label": "Count"},
            annot_kws={"size": 8} if self.output_size > 4 else {},
        )
        axes[2].set_title("LRU Confusion Matrix")
        axes[2].set_xlabel("Predicted")
        axes[2].set_ylabel("True")

        plt.tight_layout()

        if wandb.run is not None:
            wandb.log(
                {
                    f"task_6{self.task_type}_visualization": wandb.Image(fig),
                    f"task_6{self.task_type}_lstm_accuracy": results["lstm"]["acc"],
                    f"task_6{self.task_type}_lstm_loss": results["lstm"]["loss"],
                    f"task_6{self.task_type}_lru_accuracy": results["lru"]["acc"],
                    f"task_6{self.task_type}_lru_loss": results["lru"]["loss"],
                }
            )

        plt.close(fig)
