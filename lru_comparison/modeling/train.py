import torch
import typing


def train(model,
               train_data_loader,
               optimizer,
               criterion,
               model_type: typing.Literal["lstm-many-to-one", "lstm-many-to-many", "lru"] = "lstm-many-to-one",
               classification_evaluation_func=None,
               num_epochs=50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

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

            if isinstance(criterion, torch.nn.CrossEntropyLoss):
                B, T, V = out.size()
                loss = criterion(
                    out.view(B*T, V),        # (B*T, VOCAB_SIZE)
                    targets.view(B*T)        # (B*T)
                )
            else:
                loss = criterion(out, targets)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if classification_evaluation_func is not None:
                _, predicted = torch.max(out, dim=-1)
                evaluation_res = classification_evaluation_func(predicted, targets)
                correct += evaluation_res[0]
                total += evaluation_res[1]

        epoch_loss = running_loss / len(train_data_loader)

        if epoch % 10 == 0 or epoch == num_epochs-1:
            print(
                f"Epoch [{epoch+1}/{num_epochs}] "
                f"Loss: {epoch_loss:.4f} "
            )

            if classification_evaluation_func is not None:
                epoch_acc = correct / total
                print(f"Acc: {epoch_acc:.4f}")
