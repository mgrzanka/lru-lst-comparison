import numpy as np
import wandb

from lru_comparison.experiments.exp6_temporal_order.exp6_experiment import (
    TemporalOrderExperiment,
)
from lru_comparison.utils import set_seed

seeds = [42, 52, 62, 72, 82]

hidden_size = 64
batch_size = 20
lr = 1e-4
n_epochs = 800

N_TESTS = 5


def run_experiment(task_type):
    wandb_cfg_base = {
        "task": f"6{task_type}",
        "epochs": n_epochs,
        "hidden_size": hidden_size,
        "batch_size": batch_size,
        "lr": lr,
    }

    all_results = []

    for i in range(N_TESTS):
        seed = seeds[i]
        set_seed(seed)

        print(f"TEST {i+1}/{N_TESTS} - Task 6{task_type}")

        wandb_config = {**wandb_cfg_base, "run": i, "seed": seed}
        wandb.init(
            project="LSTM_LRU_EXPERIMENT_6",
            name=f"task_6{task_type}_run{i}",
            config=wandb_config,
            reinit=True,
            tags=[f"task_6{task_type}", f"run_{i}"],
        )

        experiment = TemporalOrderExperiment(
            task_type=task_type,
            lr=lr,
            batch_size=batch_size,
            hidden_size=hidden_size,
            n_samples_train=1000,
            n_samples_test=1000,
            seed=seed,
        )
        results = experiment.run_experiment()
        all_results.append(results)

        wandb.finish()

    _log_summary_statistics(task_type, all_results, wandb_cfg_base)


def _log_summary_statistics(task_type, all_results, wandb_cfg_base):
    lstm_accs = [r["lstm"]["acc"] for r in all_results]
    lstm_losses = [r["lstm"]["loss"] for r in all_results]
    lru_accs = [r["lru"]["acc"] for r in all_results]
    lru_losses = [r["lru"]["loss"] for r in all_results]

    summary = {
        f"task_6{task_type}_summary_lstm_acc_mean": np.mean(lstm_accs),
        f"task_6{task_type}_summary_lstm_acc_std": np.std(lstm_accs),
        f"task_6{task_type}_summary_lstm_acc_min": np.min(lstm_accs),
        f"task_6{task_type}_summary_lstm_acc_max": np.max(lstm_accs),
        f"task_6{task_type}_summary_lstm_loss_mean": np.mean(lstm_losses),
        f"task_6{task_type}_summary_lstm_loss_std": np.std(lstm_losses),
        f"task_6{task_type}_summary_lstm_loss_min": np.min(lstm_losses),
        f"task_6{task_type}_summary_lstm_loss_max": np.max(lstm_losses),
        f"task_6{task_type}_summary_lru_acc_mean": np.mean(lru_accs),
        f"task_6{task_type}_summary_lru_acc_std": np.std(lru_accs),
        f"task_6{task_type}_summary_lru_acc_min": np.min(lru_accs),
        f"task_6{task_type}_summary_lru_acc_max": np.max(lru_accs),
        f"task_6{task_type}_summary_lru_loss_mean": np.mean(lru_losses),
        f"task_6{task_type}_summary_lru_loss_std": np.std(lru_losses),
        f"task_6{task_type}_summary_lru_loss_min": np.min(lru_losses),
        f"task_6{task_type}_summary_lru_loss_max": np.max(lru_losses),
    }

    wandb.init(
        project="LSTM_LRU_EXPERIMENT_6",
        name=f"task_6{task_type}_summary",
        config={**wandb_cfg_base, "type": "summary"},
        reinit=True,
        tags=[f"task_6{task_type}", "summary"],
    )
    wandb.log(summary)
    wandb.finish()

    print(f"\n=== Task 6{task_type} Summary (over {len(all_results)} runs) ===")
    print(
        f"LSTM - Accuracy: {np.mean(lstm_accs):.4f} ± {np.std(lstm_accs):.4f} [{np.min(lstm_accs):.4f}, {np.max(lstm_accs):.4f}]"
    )
    print(
        f"LSTM - Loss: {np.mean(lstm_losses):.4f} ± {np.std(lstm_losses):.4f} [{np.min(lstm_losses):.4f}, {np.max(lstm_losses):.4f}]"
    )
    print(
        f"LRU  - Accuracy: {np.mean(lru_accs):.4f} ± {np.std(lru_accs):.4f} [{np.min(lru_accs):.4f}, {np.max(lru_accs):.4f}]"
    )
    print(
        f"LRU  - Loss: {np.mean(lru_losses):.4f} ± {np.std(lru_losses):.4f} [{np.min(lru_losses):.4f}, {np.max(lru_losses):.4f}]"
    )


if __name__ == "__main__":
    types = ["a", "b"]
    for t_type in types:
        run_experiment(t_type)
