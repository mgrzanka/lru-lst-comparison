import typing

import numpy as np
import torch

from src.modeling.evaluate import evaluate
import wandb


def train(
    model,
    train_data_loader,
    val_data_loader,
    optimizer,
    criterion,
    num_epochs,
    model_type: typing.Literal[
        "lstm-many-to-one", "lstm-many-to-many", "lru"
    ] = "lstm-many-to-one",
    wandb_cfg=None,
    classification_evaluation_func=None,
    only_last_timestep_error=False,
    PAD: int | None = None,
    for_loss_transformations=None,
    model_name=None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    if wandb_cfg:
        wandb.init(project=f"{wandb_cfg['name']}_TRAINING", config=wandb_cfg["config"])

    prefix = f"{model_name}_" if model_name else ""

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch in train_data_loader:
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                inputs, targets = batch[0], batch[1]
            else:
                raise ValueError(
                    "Each batch must contain at least (inputs, targets). "
                    f"Got batch of type {type(batch)} with len={len(batch) if hasattr(batch, '__len__') else 'N/A'}"
                )

            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            if model_type == "lru":
                out = model(inputs)
            else:
                out, hidden = model(inputs, lstm_type=model_type)

            if PAD is not None:
                if out.dim() == 3 and out.size(1) > 1:
                    if inputs.dim() == 2:
                        seq_lengths = (inputs != PAD).sum(dim=1)
                    elif inputs.dim() == 3:
                        seq_lengths = (inputs != PAD).any(dim=-1).long().sum(dim=1)
                    else:
                        raise ValueError(f"Unsupported input dimension: {inputs.dim()}")

                    last_valid_indices = seq_lengths - 1  # PADing is only for many-to-one
                    batch_indices = torch.arange(inputs.size(0)).to(inputs.device)

                    out = out[batch_indices, last_valid_indices]
                    out = out.unsqueeze(1)
                if for_loss_transformations:
                    targets = for_loss_transformations(targets)

            if isinstance(criterion, torch.nn.CrossEntropyLoss):
                B, T, V = out.size()
                if model_type == "lstm-many-to-one" or only_last_timestep_error:
                    targets_ce = targets if len(targets.shape) == 1 else targets[:, -1]
                    out_ce = out[:, -1, :]
                else:
                    targets_ce = targets.reshape(B * T)
                    out_ce = out.reshape(B * T, V)
                loss = criterion(out_ce, targets_ce)
            else:
                if only_last_timestep_error:
                    out_mse = out[:, -1, :]
                    loss = criterion(out_mse, targets)
                else:
                    loss = criterion(out, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

            if classification_evaluation_func is not None:
                if isinstance(criterion, torch.nn.CrossEntropyLoss):
                    _, predicted = torch.max(out, dim=-1)
                else:
                    predicted = out
                eval_res = classification_evaluation_func(predicted, targets)
                correct += eval_res[0]
                total += eval_res[1]

        all_preds, all_targets, val_loss, val_acc = evaluate(
            model,
            val_data_loader,
            criterion,
            model_type,
            classification_evaluation_func,
            only_last_timestep_error,
            PAD,
            for_loss_transformations,
            wandb_cfg=None,
            model_name=model_name,
            log_to_wandb=False,
            print_acc=False,
        )
        train_epoch_loss = running_loss / len(train_data_loader)

        train_epoch_acc, val_preds_counts, val_targets_counts = None, None, None
        if classification_evaluation_func is not None:
            train_epoch_acc = correct / total
            if all_preds.dtype in [np.int64, np.int32] and all_targets.dtype in [
                np.int64,
                np.int32,
            ]:
                val_preds_counts = np.bincount(all_preds)
                val_targets_counts = np.bincount(all_targets)
            else:
                val_preds_counts = (
                    wandb.Histogram(all_preds.tolist()) if wandb.run is not None else None
                )
                val_targets_counts = (
                    wandb.Histogram(all_targets.tolist()) if wandb.run is not None else None
                )

        log_interval = max(1, num_epochs // 10)

        if epoch % log_interval == 0 or epoch == num_epochs - 1:
            print(f"Epoch [{epoch+1}/{num_epochs}] " f"Loss: {train_epoch_loss:.4f} ")
            if classification_evaluation_func is not None:
                print(f"Train acc: {train_epoch_acc:.4f}, Val acc: {val_acc}")

        if wandb.run is not None:
            log_dict = {
                f"{prefix}train_loss": train_epoch_loss,
                f"{prefix}train_accuracy": train_epoch_acc,
                f"{prefix}val_loss": val_loss,
                f"{prefix}val_accuracy": val_acc,
                f"{prefix}val_preds_counts": val_preds_counts,
                f"{prefix}val_targets_counts": val_targets_counts,
                "epoch": epoch,
            }
            wandb.log(log_dict)
