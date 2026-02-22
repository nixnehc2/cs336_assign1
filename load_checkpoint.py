import torch

def load_checkpoint(src, model, optimizer):
    state_dict=torch.load(src)
    model.load_state_dict(state_dict['model_state'])
    optimizer.load_state_dict(state_dict['optimizer_state'])
    return state_dict['iteration']
    