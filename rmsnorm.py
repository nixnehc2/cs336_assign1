import torch
import math
from einops import reduce,einsum

class RMSNorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model=d_model
        self.eps=1e-5
        self.g=torch.nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype= x.dtype
        x = x.to(torch.float32)

        RMS_x=reduce(x,'... d_model -> ... 1',
                     lambda arr, reduced_axes : torch.sqrt((arr**2).mean(dim=reduced_axes)+self.eps)
                     )
        return einsum(x/RMS_x, self.g,"... d_model , d_model -> ... d_model ")
