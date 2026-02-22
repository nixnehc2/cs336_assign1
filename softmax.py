import torch

class Softmax(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x: torch.Tensor, dim: int):
        ax=x.max(dim=dim,keepdim=True)[0]
        x = x - ax
        x = torch.exp(x)
        sum_x = torch.sum(x,dim,keepdim=True)
        return x / sum_x