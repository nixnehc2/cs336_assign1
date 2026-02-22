import torch

class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.W=torch.nn.Parameter(torch.empty(num_embeddings,embedding_dim))
        torch.nn.init.trunc_normal_(self.W,0,1,-3,3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.W[token_ids] # batch_size * seq_len * d_model * 2