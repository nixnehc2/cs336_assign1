import torch
from .embedding import Embedding
from .transformer_block import Transformer_Block
from .rmsnorm import RMSNorm
from .linear import Linear
from .softmax import Softmax
from .RoPE import RoPE

class Transformer_lm(torch.nn.Module):
    def __init__(
        self,
        vocab_size,
        contest_length,
        d_model,
        num_layers,
        num_heads,
        d_ff,
        rope_theta
    ) -> torch.Tensor:
        super().__init__()
        self.vocab_size=vocab_size
        self.contest_length=contest_length
        self.d_model=d_model
        self.num_layers=num_layers
        self.num_heads=num_heads
        self.d_ff=d_ff

        self.rope=RoPE(rope_theta,d_model//num_heads,contest_length)

        self.embedding=Embedding(vocab_size,d_model)
        self.block=torch.nn.ModuleList([
            Transformer_Block(d_model,num_heads,d_ff) for _ in range(num_layers)
        ])
        self.norm=RMSNorm(d_model)
        self.linear=Linear(d_model,vocab_size)
        self.softmax=Softmax()

    def forward(self,in_indices) -> torch.Tensor:

        out=self.embedding.forward(in_indices)
        # num_layers * ( batch_size*seq_len^2*d_model/head_nums+batch_size*seq_len*d_model^2+batch_size*seq_len*d_ffn*d_model)
        for i in range(self.num_layers):
            out=self.block[i].forward(out,self.rope)
        out=self.norm.forward(out)
        # batch_size * seq_len * d_model * vacab_size
        out=self.linear.forward(out)
        # 测试不需要softmax
        # out=self.softmax.forward(out, -1)
        return out