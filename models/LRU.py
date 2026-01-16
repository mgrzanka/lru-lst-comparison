<<<<<<< HEAD
import math
import torch
import torch.nn as nn
import torch.fft as fft


class LRU(nn.Module):
    def __init__(self, hidden_size, output_size,
                 input_size: int | None = None,
                 emb_dim: int | None = None,
                 vocab_size: int | None = None,
                 r_min=0.0, r_max=1.0):
        """
        Custom implementation of LRU model. Supports recursive and convolutional modes.
        Params:
            :param hidden_size: length of hidden state vector
            :param output_size: length of output vector
            :param input_size:  length of input vector, use only for **continuous** data
            :param emb_dim:     length of embedding vector, use only for **symbolic** data
            :param vocab_size:  length of embedding dictionary
        """
        super().__init__()
        self.hidden_size = hidden_size

        # First layer
        lru_input_size = input_size
        if input_size is not None:  # for continuous data
            self.input_layer = nn.Sequential(
                nn.Linear(input_size, 4 * input_size),
                nn.GELU(),
                nn.Linear(4 * input_size, hidden_size)
            )
            lru_input_size = hidden_size
        elif emb_dim is not None and vocab_size is not None:    # symbolic data need embedding
            self.input_layer = nn.Embedding(
                vocab_size,
                emb_dim,
                padding_idx=0
            )
            lru_input_size = emb_dim
        else:
            raise ValueError("Provide input_size for continuous data or emb_dim and vocab_size for symbolic data.")

        # LRU block
        u1 = torch.rand(hidden_size)
        u2 = torch.rand(hidden_size) * 6.24

        self.nu_log = nn.Parameter(torch.log(-0.5 * torch.log(u1 * (r_max**2 - r_min**2) + r_min**2)))
        self.theta_log = nn.Parameter(torch.log(u2))
        self.gamma_log = nn.Parameter(
            0.5 * torch.log(1 - torch.exp(-2 * torch.exp(self.nu_log)))
        )

        self.B_re = nn.Parameter(torch.randn(hidden_size, lru_input_size) / math.sqrt(lru_input_size))
        self.B_im = nn.Parameter(torch.randn(hidden_size, lru_input_size) / math.sqrt(lru_input_size))

        self.C_re = nn.Parameter(torch.randn(output_size, hidden_size) / math.sqrt(hidden_size))
        self.C_im = nn.Parameter(torch.randn(output_size, hidden_size) / math.sqrt(hidden_size))

        self.D = nn.Parameter(torch.randn(output_size, lru_input_size))

        # Project output
        self.output_mlp = nn.Sequential(
            nn.Linear(output_size, output_size * 2),
            nn.GELU(),
            nn.Linear(output_size * 2, output_size)
        )

    def step(self, input, state=None):
        """
        Performs one step from t to t+1. Use for evaluating.
        Params:
            :param input: (Batch, Input_Size) for continuous or (Batch,) for symbolic
            :param state: (Batch, Hidden_Size), complex
        """
        batch_size = input.shape[0]

        if state is None:
            state = torch.zeros(batch_size, self.hidden_size, device=input.device, dtype=torch.cfloat)

        if len(input.shape) == 1:  # symbolic data: (Batch,)
            processed_input = self.input_layer(input)
        else:  # continuous data: (Batch, input_size)
            processed_input = self.input_layer(input)

        nu = torch.exp(self.nu_log)
        theta = torch.exp(self.theta_log)
        lambda_val = torch.exp(-nu + 1j * theta)

        gamma_val = torch.exp(self.gamma_log)

        B = torch.complex(self.B_re, self.B_im)
        C = torch.complex(self.C_re, self.C_im)

        # x_{t+1} = lambda * x_t + gamma * B * u_t
        input_projected = torch.matmul(processed_input.to(torch.cfloat), B.t()) # Input (B, In) @ B.T (In, Hidden) -> (B, Hidden)
        new_state = (lambda_val * state) + (gamma_val * input_projected)

        state_projected = torch.matmul(new_state, C.t())
        raw_out = state_projected.real + torch.matmul(processed_input, self.D.t())
        out = self.output_mlp(raw_out)

        return out, new_state

    def forward_inference(self, input):
        """
        Recursive mode using step function. Use for evaluating.
        Params:
            :param input: (Batch, Seq_Len, Input_Size) for continuous or (Batch, Seq_Len) for symbolic
        """
        outputs = []
        state = None

        if len(input.shape) == 2:  # symbolic data: (Batch, Seq_Len)
            seq_len = input.shape[1]
            for t in range(seq_len):
                input_t = input[:, t]  # (Batch,)
                out_t, state = self.step(input_t, state)
                outputs.append(out_t)
        else:  # continuous data: (Batch, Seq_Len, Input_Size)
            _, seq_len, _ = input.shape
            for t in range(seq_len):
                input_t = input[:, t, :]  # (Batch, Input_Size)
                out_t, state = self.step(input_t, state)
                outputs.append(out_t)

        out = torch.stack(outputs, dim=1)
        return out, state

    def forward(self, input):
        """
        Convolutional mode. Use for training.
        Params:
            :param input: (Batch, Seq_Len, Input_Size) for continuous or (Batch, Seq_Len) for symbolic
        """
        if len(input.shape) == 2:  # symbolic data: (Batch, Seq_Len)
            processed_input = self.input_layer(input)  # (Batch, Seq_Len, emb_dim)
            seq_len = input.shape[1]
        else:  # continuous data: (Batch, Seq_Len, Input_Size)
            processed_input = self.input_layer(input)  # (Batch, Seq_Len, hidden_size)
            seq_len = input.shape[1]

        nu = torch.exp(self.nu_log)
        theta = torch.exp(self.theta_log)
        gamma_val = torch.exp(self.gamma_log)

        B = torch.complex(self.B_re, self.B_im)
        C = torch.complex(self.C_re, self.C_im)

        # Kernel
        range_tensor = torch.arange(seq_len, device=processed_input.device)   # [0, 1, 2, ..., L-1]
        log_lambda = -nu + 1j * theta
        log_powers = torch.outer(range_tensor, log_lambda) # log(lambda^t) = t * log(lambda)
        A_power_t = torch.exp(log_powers)
        kernel = A_power_t * gamma_val.unsqueeze(0) # K_t = A^t * gamma

        # FFT
        input_projected = torch.matmul(processed_input.to(torch.cfloat), B.t())
        u_f = fft.fft(input_projected, n=2*seq_len, dim=1)
        k_f = fft.fft(kernel, n=2*seq_len, dim=0).unsqueeze(0)
        y_f = u_f * k_f
        y_out = fft.ifft(y_f, n=2*seq_len, dim=1)
        y_out = y_out[:, :seq_len, :]   # delete padding

        out_projected = torch.matmul(y_out, C.t())
        raw_out = out_projected.real + torch.matmul(processed_input, self.D.t())
        out = self.output_mlp(raw_out)

        return out
=======
import torch
from torch import nn

class LRU(nn.Module):

    def __init__(self,input_size, hidden_size, output_size):
        super().__init__()
        u1 = torch.rand(hidden_size)
        u2 = torch.rand(hidden_size) * 6.24
        self.nu_log = nn.Parameter(torch.log(u1))
        self.theta_log = nn.Parameter(torch.log(u2))
        self.B = nn.Parameter(torch.randn(hidden_size, input_size, dtype=torch.cfloat))
        self.C = nn.Parameter(torch.randn(output_size, hidden_size, dtype=torch.cfloat))
        self.D = nn.Parameter(torch.randn(output_size, input_size))


    def forward(self, input, state):
        lambda_real = torch.exp(-torch.exp(self.nu_log))
        lambda_im = torch.exp(self.theta_log)
        lambda_val = torch.exp(lambda_real + 1j*lambda_im)
        gamma_in = torch.clamp((1 - torch.pow(torch.abs(lambda_val), 2)), min=1e-6)
        gamma = torch.sqrt(gamma_in)
        state = (
        torch.diag(lambda_val) @ state
        + gamma * (self.B @ input)
        )
        out = (self.C@state).real + self.D@input.to(dtype=self.D.dtype)
        out = torch.softmax(out, -1)
        return out, state.detach()


>>>>>>> develop
