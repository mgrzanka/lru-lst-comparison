from typing import Literal
import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super(LSTM, self).__init__()

        self.input_mlp = nn.Sequential(
            nn.Linear(input_size, 4 * input_size),
            nn.GELU(),
            nn.Linear(4 * input_size, hidden_size)
        )

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.output_mlp = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(
        self,
        input_seq: torch.Tensor,
        hidden_in: torch.Tensor,
        mem_in: torch.Tensor,
        type: Literal["many-to-one", "many-to-many"] = "many-to-one"
    ):
        """
        Params:
            input_seq(torch.Tensor): Input data in shape (batch_size, seq_len, input_size)
            hidden_in(torch.Tensor): Initial hidden state (h_0)
            mem_in(torch.Tensor): Initial cell state (c_0)
            type(str): many-to-one or many-to-many

        Returns:
            predictions:
                (batch_size, seq_len, output_size) for many-to-many
                (batch_size, 1, output_size) for many-to-one
        """
        if type not in ("many-to-one", "many-to-many"):
            raise ValueError("Wrong LSTM type")

        input_mlp_out = self.input_mlp(input_seq)
        lstm_out, _ = self.lstm(input_mlp_out, (hidden_in, mem_in))

        if type == "many-to-one":
            out = lstm_out[:, -1, :]          # (batch, hidden_size)
            out = self.output_mlp(out).unsqueeze(1)  # -> (batch, 1, output_size)
        else:
            out = self.output_mlp(lstm_out)   # (batch, seq_len, output_size)

        return out
