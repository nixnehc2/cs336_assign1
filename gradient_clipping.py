import torch

def gradient_clipping(list_t,M,eps=1e-6) -> None:
    total_norm=0.0
    for t in list_t:
        if(t.grad==None):
            continue
        total_norm = total_norm + torch.sum(t.grad.data**2)
    total_norm = torch.sqrt(total_norm)
    if(total_norm<M+eps):
        return
    for t in list_t:
        if(t.grad==None):
            continue
        t.grad.data = t.grad.data / (total_norm + eps) * M