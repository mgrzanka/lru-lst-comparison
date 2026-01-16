import wandb

from lru_comparison.experiments.exp3_noise_and_singla_on_same_chanel.exp3_experiment import (
    NoiseMemorySeqExp,
)

hidden_size = 64
batch_size = 32
lr = 1e-3
n_epochs = 600
gate = 0.5


def run_experiment(task_type):
    wandb_cfg_base = {
        "task": f"3{task_type}",
        "epochs": n_epochs,
        "hidden_size": hidden_size,
        "batch_size": batch_size,
        "lr": lr,
    }

    lags = [50, 100, 200, 500]

    for lag in lags:
        print(f"\nRunning: Exp3{task_type.upper()}, Lag={lag}")

        wandb_config = {**wandb_cfg_base, "lag": lag}

        wandb.init(
            project="LSTM_LRU_EXPERIMENT_3",
            name=f"task_3{task_type}_lag_{lag}_lr{lr}_hs{hidden_size}_gate{gate}",
            config=wandb_config,
            reinit=True,
            tags=[f"task_3{task_type}", f"lag_{lag}"],
        )

        experiment = NoiseMemorySeqExp(task_type, lr, batch_size, hidden_size, lag, gate)

        experiment.run_experiment()

        wandb.finish()


if __name__ == "__main__":
    types = ["a", "b", "c"]
    for t_type in types:
        run_experiment(t_type)
