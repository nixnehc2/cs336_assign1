import torch
from einops import reduce,rearrange

class Cross_entropy(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,x : torch.Tensor, targets : torch.Tensor) -> torch.float:
        x=rearrange(x,'... vocab_size ->(...) vocab_size')
        targets=rearrange(targets,'... ->(...)')
        ax = x.max(dim=-1,keepdim=True)[0]
        x = x - ax
        exp_x = torch.exp(x)
        exp_x = torch.sum(exp_x,-1,keepdim=True)
        x = torch.log(exp_x) - x

        ids = torch.arange(targets.shape[-1])
        pattern=""
        for i in range(len(targets.shape)-1):
            pattern=pattern + " 1"
        ids = rearrange(ids,'seq_len ->' + pattern + ' seq_len')
        ids = ids.expand(targets.shape)

        ans = x[ids,targets]

        return ans.mean()

