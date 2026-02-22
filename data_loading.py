import torch
import random
import numpy as np

def data_loading(dataset,batch_size,context_length,device):
    token1=[]
    token2=[]
    l=len(dataset)
    rand_seed=random.randint(1,1000000000)
    for i in range(batch_size):
        idx=(123*i*i*i+21334*i*i+7*i+1145141+rand_seed)%(l-context_length)
        token1.append(dataset[idx:(idx+context_length)])
        token2.append(dataset[(idx+1):(idx+1+context_length)])
    token1 = torch.tensor(token1, device=device)
    token2 = torch.tensor(token2, device=device)
    return (token1, token2)

def data_loading_for_memmap(dataset,batch_size,context_length,device):
    token1_np=np.empty((batch_size,context_length),dtype=dataset.dtype)
    token2_np=np.empty((batch_size,context_length),dtype=dataset.dtype)
    
    l=len(dataset)
    rand_seed=random.randint(1,1000000000)
    for i in range(batch_size):
        idx=(123*i*i*i+21334*i*i+7*i+1145141+rand_seed)%(l-context_length)
        token1_np[i]=dataset[idx:(idx+context_length)]
        token2_np[i]=dataset[(idx+1):(idx+1+context_length)]
    token1 = torch.tensor(token1_np, device=device)
    token2 = torch.tensor(token2_np, device=device)
    return (token1, token2)