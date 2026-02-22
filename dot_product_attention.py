import torch
from einops import einsum,rearrange
from .softmax import Softmax
import math

# 4 batch_size seq_len^2 d_model/num_heads
def dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor
) -> torch.Tensor:
    d_k=Q.shape[-1]
    M=einsum(Q,K,'... seq1 d_k, ... seq2 d_k -> ... seq1 seq2')
    # 2 batch_size seq_len^2 d_model/num_heads
    M=M/math.sqrt(d_k)
    M=torch.where(mask,M,-torch.inf)
    s=Softmax()
    M=s(M,-1)
    return einsum(M,V,'... seq1 seq2,... seq2 d_v -> ... seq1 d_v')
    # 2 batch_size seq_len^2 d_model/num_heads