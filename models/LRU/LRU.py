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


