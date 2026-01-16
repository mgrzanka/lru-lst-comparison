from typing import Literal
import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, hidden_size: int, output_size: int,
                 input_size: int | None = None,
                 emb_dim: int | None = None,
                 vocab_size: int | None = None):
        """
        Implementation of model that uses LSTM model for sequential data.
        Params:
            :param hidden_size: length of h_t vector of lstm block
            :param output_size: length of vector that lstm
            :param input_size:  length of input vector, use only for **continous** data
            :param emb_dim:     length of embedding vector, use only for **symbolic** data
            :param vocab_size:  length of embedding dictionary
        """
        super(LSTM, self).__init__()

        # First layer
        lstm_input_size = input_size
        if input_size is not None:  # for continous data
            self.input_layer = nn.Sequential(
                nn.Linear(input_size, 4 * input_size),
                nn.GELU(),
                nn.Linear(4 * input_size, hidden_size)
            )
            lstm_input_size = hidden_size
        elif emb_dim is not None and vocab_size is not None:    # symbolic data need embedding
            self.input_layer = nn.Embedding(
                vocab_size,
                emb_dim,
                padding_idx=0
            )
            lstm_input_size = emb_dim
        else:
            raise ValueError("Provide input_size for continous data or emb_dir and vocab_size for symbolic data.")

        # LSTM block
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        # Project output
        self.output_mlp = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(
        self,
        input_seq: torch.Tensor,
        hidden=None,
        lstm_type: Literal["many-to-one", "many-to-many"] = "many-to-one",
        lengths:torch.Tensor=None
    ):
        """Performs inference on the model.
        Params:
            input_seq(torch.Tensor): Input data in shape (batch_size, seq_len, input_size)
            hidden_in(torch.Tensor): Initial hidden state (h_0)
            mem_in(torch.Tensor): Initial cell state (c_0)
            lstm_type(str): many-to-one or many-to-many

        Returns:
            predictions:
                (batch_size, seq_len, output_size) for many-to-many
                (batch_size, 1, output_size) for many-to-one
        """
        if lstm_type not in ("lstm-many-to-one", "lstm-many-to-many"):
            raise ValueError("Wrong LSTM type")
        
        input_layer_out = self.input_layer(input_seq)
        if lengths is not None:
            x = self.input_layer(input_seq)
    
            # Pakujemy sekwencję, żeby LSTM nie liczył paddingu
            packed_x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            
            _, (h_n, c_n) = self.lstm(packed_x, hidden)
            
            # h_n[-1] to zawsze stan po OSTATNIM rzeczywistym elemencie
            out = self.output_mlp(h_n[-1]) 
            return out.unsqueeze(1), (h_n, c_n)

        else:
            lstm_out, hidden = self.lstm(input_layer_out, hidden)

        if lstm_type == "lstm-many-to-one":
            out = lstm_out[:, -1, :]                 # (batch, hidden_size)
            out = self.output_mlp(out)               # (batch, output_size)
        else:
            out = self.output_mlp(lstm_out)          # (batch, seq_len, output_size)

        return out, hidden
