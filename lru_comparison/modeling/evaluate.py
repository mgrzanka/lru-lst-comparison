import torch
import typing


def evaluate(model,
             val_data_loader,
             criterion,
             model_type: typing.Literal["lstm-many-to-one", "lstm-many-to-many", "lru"] = "lstm-many-to-one",
             classification_evaluation_func=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    val_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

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
                out, state = model.forward_inference(inputs)
            else:
                out, hidden = model(inputs, lstm_type=model_type)

            if isinstance(criterion, torch.nn.CrossEntropyLoss):
                B, T, V = out.size()
                loss = criterion(
                    out.view(B*T, V),        # (B*T, VOCAB_SIZE)
                    targets.view(B*T)        # (B*T)
                )
            else:
                loss = criterion(out, targets)

            val_loss += loss.item()

            if classification_evaluation_func is not None:
                _, predicted = torch.max(out, dim=-1)

                evaluation_res = classification_evaluation_func(predicted, targets)
                correct += evaluation_res[0]
                total += evaluation_res[1]

                all_preds.append(predicted.detach().cpu().reshape(-1))
                all_targets.append(targets.detach().cpu().reshape(-1))
            else:
                all_preds.append(out.detach().cpu().reshape(-1))
                all_targets.append(targets.detach().cpu().reshape(-1))

    val_loss /= len(val_data_loader)

    all_preds = torch.cat(all_preds).numpy().reshape(-1)
    all_targets = torch.cat(all_targets).numpy().reshape(-1)

    print(f"Val Loss: {val_loss:.4f}")

    if classification_evaluation_func is not None and total > 0:
        val_acc = correct / total
        print(f"Val Acc: {val_acc:.4f}")

    return all_preds, all_targets
