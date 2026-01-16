import typing

import torch

import wandb


def evaluate(
    model,
    val_data_loader,
    criterion,
    model_type: typing.Literal[
        "lstm-many-to-one", "lstm-many-to-many", "lru"
    ] = "lstm-many-to-one",
    classification_evaluation_func=None,
    only_last_timestep_error=False,
    PAD: int | None = None,
    for_loss_transformations=None,
    wandb_cfg=None,
    model_name=None,
    log_to_wandb=True,
    print_acc=True,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    val_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    if wandb_cfg is not None and wandb.run is None:
        wandb.init(project=f"{wandb_cfg['name']}_TESTING", config=wandb_cfg["config"])

    prefix = f"{model_name}_" if model_name else ""

    with torch.no_grad():
        for batch in val_data_loader:
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                inputs, targets = batch[0], batch[1]
            else:
                raise ValueError(
                    "Each batch must contain at least (inputs, targets). "
                    f"Got batch of type {type(batch)} with len={len(batch) if hasattr(batch, '__len__') else 'N/A'}"
                )
            inputs = inputs.to(device)
            targets = targets.to(device)

            if model_type == "lru":
                # out, state = model.forward_inference(inputs)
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

                    last_valid_indices = seq_lengths - 1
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
                    if out.dim() == 3:
                        out_final = out[:, -1, :]
                    else:
                        out_final = out
                    if targets.dim() == 1:
                        targets = targets.unsqueeze(1)
                    loss = criterion(out_final, targets)
                else:
                    loss = criterion(out, targets)

            val_loss += loss.item()

            if classification_evaluation_func is not None:
                if isinstance(criterion, torch.nn.CrossEntropyLoss):
                    _, predicted = torch.max(out, dim=-1)
                else:
                    predicted = out

                evaluation_res = classification_evaluation_func(predicted, targets)
                correct += evaluation_res[0]
                total += evaluation_res[1]

                all_preds.append(predicted.detach().cpu().reshape(-1))
                if targets.dim() > 1 and targets.shape[-1] > 1:  # one-hot
                    _, target_classes = torch.max(targets, dim=-1)
                    all_targets.append(target_classes.detach().cpu().reshape(-1))
                else:
                    all_targets.append(targets.detach().cpu().reshape(-1).long())
            else:
                all_preds.append(out.detach().cpu().reshape(-1))
                all_targets.append(targets.detach().cpu().reshape(-1))

    val_loss /= len(val_data_loader)
    val_acc = None
    if classification_evaluation_func is not None and total > 0:
        val_acc = correct / total

    all_preds = torch.cat(all_preds).numpy().reshape(-1)
    all_targets = torch.cat(all_targets).numpy().reshape(-1)

    if print_acc:
        print(f"Val Loss: {val_loss:.4f}")
        if classification_evaluation_func is not None:
            print(f"Val Acc: {val_acc:.4f}")

    if log_to_wandb and wandb.run is not None:
        log_dict = {
            f"{prefix}test_loss": val_loss,
            f"{prefix}test_accuracy": val_acc,
        }
        wandb.log(log_dict)

    return all_preds, all_targets, val_loss, val_acc
