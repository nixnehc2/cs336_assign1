import torch
import math
from typing import Optional
from collections.abc import Callable

class AdamW(torch.optim.Optimizer):
    def __init__(self,params,lr,weight_decay,betas,eps):
        defaults={
            'alpha':lr,
            'beta1':betas[0],
            'beta2':betas[1],
            'eps':eps,
            'Lambda':weight_decay
        }
        super().__init__(params,defaults)

    def step(self, closure : Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            alpha=group['alpha']
            beta1=group['beta1']
            beta2=group['beta2']
            eps=group['eps']
            Lambda=group['Lambda']
            for p in group['params']:
                if(p.grad is None):
                    continue
                state=self.state[p]
                g=p.grad.data
                state['m']=beta1*state.get('m',0)+(1-beta1)*g
                state['v']=beta2*state.get('v',0)+(1-beta2)*g*g
                state['t']=state.get('t',0)+1
                alpha_t=alpha*math.sqrt(1-(beta2**state['t']))/(1-(beta1**state['t']))
                p.data = p.data - alpha_t * state['m'] / (torch.sqrt(state['v'])+eps)
                p.data = p.data - alpha*Lambda*p.data
        
        return loss