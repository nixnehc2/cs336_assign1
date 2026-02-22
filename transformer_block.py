import torch 
from .rmsnorm import RMSNorm
from .multihead_self_attention import Multihead_Self_Attention
from .positionwise_feedforward import SwiGLU
import math

def init_matrix(d_in,d_out):
    M=torch.empty(d_in,d_out)
    init_std=math.sqrt(2.0/(d_in+d_out))
    torch.nn.init.trunc_normal_(M,0,init_std,-3*init_std,3*init_std)
    return M

class Transformer_Block(torch.nn.Module):
    def __init__(self,d_model,num_heads,d_ff):
        super().__init__()
        self.d_model=d_model
        self.num_heads=num_heads
        self.d_ff=d_ff
        self.rms1=RMSNorm(d_model)
        self.rms2=RMSNorm(d_model)
        self.ffn=SwiGLU(d_model,d_ff)
        self.Multihead=Multihead_Self_Attention(d_model,num_heads)
        
    def forward(self,in_features,rope):
        # batch_size*seq_len^2*d_model/head_nums+batch_size*seq_len*d_model^2+batch_size*seq_len*d_ffn*d_model
        out1=in_features + self.Multihead.forward_with_rope(self.rms1.forward(in_features),rope)
        return out1 + self.ffn.forward(self.rms2.forward(out1))