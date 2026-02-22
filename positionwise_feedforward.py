import torch
import math
from einops import einsum

class SwiGLU(torch.nn.Module):
    def __init__(self,d_model,d_ff=None):
        super().__init__()
        self.d_model=d_model
        if(d_ff==None):
            self.d_ff=math.ceil(float(d_model)*8/3/64)*64
        else:
            self.d_ff=d_ff
        self.W1=torch.nn.Parameter(torch.empty(self.d_ff,self.d_model))
        self.W2=torch.nn.Parameter(torch.empty(self.d_model,self.d_ff))
        self.W3=torch.nn.Parameter(torch.empty(self.d_ff,self.d_model))
        init_std=math.sqrt(2.0/(self.d_model+self.d_ff))
        torch.nn.init.trunc_normal_(self.W1,0,init_std,-3*init_std,3*init_std)
        torch.nn.init.trunc_normal_(self.W2,0,init_std,-3*init_std,3*init_std)
        torch.nn.init.trunc_normal_(self.W3,0,init_std,-3*init_std,3*init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        #6 batch_size d_model d_ff 
        x1=einsum(x,self.W1,'... d_model, d_ff d_model -> ... d_ff')
        x3=einsum(x,self.W3,'... d_model, d_ff d_model -> ... d_ff')
        x2=x1*torch.sigmoid(x1)
        x4=x2*x3
        return einsum(x4,self.W2,'... d_ff, d_model d_ff -> ... d_model')