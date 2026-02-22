import torch
from einops import einsum,rearrange

class RoPE(torch.nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.d_k=d_k
        x_k=torch.arange(int(d_k//2),dtype=torch.float32)
        x_k=theta**(-(2*x_k)/d_k)
        theta_buffer=einsum(torch.arange(max_seq_len),x_k,'i , k -> i k')
        self.register_buffer('cos_buffer',torch.cos(theta_buffer),persistent=False)
        self.register_buffer('sin_buffer',torch.sin(theta_buffer),persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor = None) -> torch.Tensor:
        # batch_size * seq_len * d_model/2 * 2 * 2 * 2 =4 batch_size seq_len d_model
        if(token_positions == None):
            B=torch.arange(x.shape[-2])
            pattern=""
            for i in range(len(x.shape)-2):
                pattern = pattern + " 1"
            B=rearrange(B,'seq_len -> ' + pattern + " seq_len")
            B = B.expand(x.shape[ : -1])
            token_positions=B

        x1=rearrange(x,'... (d_k1 d2) -> ... d_k1 d2',d2=2)
        x1=x1.float()
        
        d_value=torch.arange(int(self.d_k/2))
        token_pattern=""
        for _ in range(len(token_positions.shape)):
            token_pattern+="1 "
        d_value=rearrange(d_value,'d_k -> '+token_pattern + 'd_k')
        site_value=rearrange(token_positions,'... -> ... 1')
        row1=torch.stack([self.cos_buffer[site_value , d_value],-self.sin_buffer[site_value , d_value]],dim=-1)
        row2=torch.stack([self.sin_buffer[site_value , d_value],self.cos_buffer[site_value , d_value]],dim=-1)
        matrix=torch.stack([row1,row2],dim=-2)
        x2=einsum(x1,matrix,'... c2 , ... c1 c2 -> ... c1')
        x3=rearrange(x2,'... d_k d2 -> ... (d_k d2)')
        return x3

# t=RoPE(10000,64,12)