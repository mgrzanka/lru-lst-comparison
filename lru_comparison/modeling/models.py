import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Literal



class RecursiveModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, recursive_model_type: Literal["LRU", "LSTM"]):
        super().__init__()
        if recursive_model_type == 'LRU':
            self.recursive_block = LRU(input_size, hidden_size, output_size)
        else:
            self.recursive_block = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        output, _ = self.recursive_block(x)
        # @TODO: LRUBlock przetwarza pojedynczy krok czasowy, trzeba przejść po całej sekwencji.
        return self.output_layer(output[:, -1, :])



class LRU(nn.Module):

    def __init__(self,input_size, hidden_size, output_size):

        super().__init__()

        self.nu_log = nn.Parameter(torch.randn(hidden_size)*0.1)
        self.theta_log = nn.Parameter(torch.randn(hidden_size)*0.1)


        self.B = nn.Parameter(torch.randn((hidden_size, input_size))*0.1)

        self.C = nn.Linear(hidden_size, output_size)


    #self.state = torch.complex(torch.zeros(hidden_size), torch.zeros(hidden_size))

    def forward(self, input, state):
        lambda_real = torch.exp(-torch.exp(self.nu_log))
        lambda_im = torch.exp(self.theta_log)
        lambda_val = torch.complex(lambda_real, lambda_im)
        gamma_in = torch.clamp((1 - torch.pow(torch.abs(lambda_val), 2)), min=1e-6)
        gamma = torch.sqrt(gamma_in)
        state = (
        torch.matmul(torch.diag(lambda_val), state)
        + torch.mul(gamma, torch.matmul(self.B, input))
        )
        state_real = state.real
        return self.C(state_real), state.detach()
