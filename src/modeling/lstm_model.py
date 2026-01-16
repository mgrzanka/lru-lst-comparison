from typing import Literal

import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        output_size: int,
        input_size: int | None = None,
        emb_dim: int | None = None,
        vocab_size: int | None = None,
        num_layers: int = 1,
    ):
        """
        Implementation of model that uses LSTM for sequential data.

        Params:
            hidden_size: length of h_t vector of LSTM block
            output_size: length of output vector
            input_size: length of input vector (use for continuous data)
            emb_dim: length of embedding vector (use for symbolic data)
            vocab_size: embedding dictionary size
        """
        super(LSTM, self).__init__()

        # First layer
        lstm_input_size = input_size
        if input_size is not None:  # for continuous data
            self.input_layer = nn.Sequential(
                nn.Linear(input_size, 4 * input_size),
                nn.GELU(),
                nn.Linear(4 * input_size, hidden_size),
            )
            lstm_input_size = hidden_size
        elif emb_dim is not None and vocab_size is not None:  # symbolic data
            self.input_layer = nn.Embedding(
                vocab_size,
                emb_dim,
            )
            lstm_input_size = emb_dim
        else:
            raise ValueError(
                "Provide input_size for continuous data or emb_dim and vocab_size for symbolic data."
            )

        # LSTM block
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        # Project output
        self.output_mlp = nn.Sequential(
            nn.Linear(hidden_size, output_size * 2),
            nn.GELU(),
            nn.Linear(output_size * 2, output_size),
        )

    def forward(
        self,
        input_seq: torch.Tensor,
        hidden=None,
        lstm_type: Literal["many-to-one", "many-to-many"] = "many-to-one",
    ):
        """
        Performs inference on the model.

        Returns:
            predictions:
                (batch_size, seq_len, output_size) for many-to-many
                (batch_size, 1, output_size) for many-to-one
        """
        if lstm_type not in ("lstm-many-to-one", "lstm-many-to-many"):
            raise ValueError("Wrong LSTM type")

        input_layer_out = self.input_layer(input_seq)
        lstm_out, hidden = self.lstm(input_layer_out, hidden)

        if lstm_type == "lstm-many-to-one":
            out = lstm_out[:, -1, :]  # (batch, hidden_size)
            out = self.output_mlp(out).unsqueeze(1)  # (batch, 1, output_size)
        else:
            out = self.output_mlp(lstm_out)  # (batch, seq_len, output_size)

        return out, hidden

    def __str__(self) -> str:
        try:
            if isinstance(self.input_layer, nn.Embedding):
                input_info = f"emb_dim={self.input_layer.embedding_dim}, vocab_size={self.input_layer.num_embeddings}"
            else:
                first = self.input_layer[0]
                input_info = f"input_size={getattr(first, 'in_features', '?')}"
        except Exception:
            input_info = "input_size=?"

        num_layers = getattr(self.lstm, "num_layers", "?")
        hidden_size = getattr(self.lstm, "hidden_size", "?")

        out_size = "?"
        try:
            for m in self.output_mlp:
                if isinstance(m, nn.Linear):
                    out_size = m.out_features
                    break
        except Exception:
            out_size = "?"

        return f"LSTM(hidden_size={hidden_size}, output_size={out_size}, num_layers={num_layers}, {input_info})"
