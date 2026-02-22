import torch
from einops import einsum,rearrange
from .RoPE import RoPE
from .dot_product_attention import dot_product_attention
import math

def init_matrix(d_in,d_out):
    M=torch.empty(d_in,d_out)
    init_std=math.sqrt(2.0/(d_in+d_out))
    torch.nn.init.trunc_normal_(M,0,init_std,-3*init_std,3*init_std)
    return M

class Multihead_Self_Attention(torch.nn.Module):
    def __init__(self,d_model,num_heads):
        super().__init__()
        self.d_model=d_model
        self.num_heads=num_heads
        self.q_proj_weight = torch.nn.Parameter(init_matrix(d_model,d_model))
        self.k_proj_weight = torch.nn.Parameter(init_matrix(d_model,d_model))
        self.v_proj_weight = torch.nn.Parameter(init_matrix(d_model,d_model))
        self.o_proj_weight = torch.nn.Parameter(init_matrix(d_model,d_model))

    def forward_without_RoPE(self,in_features) -> torch.Tensor:
        Q=einsum(self.q_proj_weight,in_features,'hd_k d_in , ... seq_len d_in -> ... seq_len hd_k')
        K=einsum(self.k_proj_weight,in_features,'hd_k d_in , ... seq_len d_in -> ... seq_len hd_k')
        V=einsum(self.v_proj_weight,in_features,'hd_v d_in , ... seq_len d_in -> ... seq_len hd_v')

        seq_len=in_features.shape[-2]

        Q=rearrange(Q,'... seq_len (h d_k) -> ... h seq_len d_k',h=self.num_heads)
        K=rearrange(K,'... seq_len (h d_k) -> ... h seq_len d_k',h=self.num_heads)
        V=rearrange(V,'... seq_len (h d_v) -> ... h seq_len d_v',h=self.num_heads)

        mask = rearrange(torch.triu(torch.ones(seq_len, seq_len, dtype=bool, device=in_features.device)), "seq1 seq2 -> seq2 seq1")

        # R=RoPE(10000.0,d_k,seq_len)
        # Q=R.forward(Q)
        # K=R.forward(K)

        multihead=dot_product_attention(Q,K,V,mask)
        multihead=rearrange(multihead,'... h seq_len d_v -> ... seq_len (h d_v)')

        return einsum(self.o_proj_weight,multihead,'d_model hd_v , ... seq_len hd_v -> ... seq_len d_model')

    def forward_with_rope(self,in_features,shared_RoPE,token_positions=None) -> torch.Tensor:
        Q=einsum(self.q_proj_weight,in_features,'hd_k d_in , ... seq_len d_in -> ... seq_len hd_k')
        K=einsum(self.k_proj_weight,in_features,'hd_k d_in , ... seq_len d_in -> ... seq_len hd_k')
        V=einsum(self.v_proj_weight,in_features,'hd_v d_in , ... seq_len d_in -> ... seq_len hd_v')
        # 6 * batch_size* seq_len * d_model * d_model/num_heads
        seq_len=in_features.shape[-2]

        Q=rearrange(Q,'... seq_len (h d_k) -> ... h seq_len d_k',h=self.num_heads)
        K=rearrange(K,'... seq_len (h d_k) -> ... h seq_len d_k',h=self.num_heads)
        V=rearrange(V,'... seq_len (h d_v) -> ... h seq_len d_v',h=self.num_heads)

        mask=rearrange(torch.triu(torch.ones(seq_len,seq_len,dtype=bool,device=in_features.device)),'seq1 seq2 -> seq2 seq1')

        Q=shared_RoPE.forward(Q,token_positions)
        K=shared_RoPE.forward(K,token_positions)

        multihead=dot_product_attention(Q,K,V,mask)
        # 4 batch_size seq_len^2 d_model/d_heads
        multihead=rearrange(multihead,'... h seq_len d_v -> ... seq_len (h d_v)')

        # 2 batch_size seq_len d_model^2
        return einsum(self.o_proj_weight,multihead,'d_model hd_v , ... seq_len hd_v -> ... seq_len d_model')