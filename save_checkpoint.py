import torch

def save_checkpoint(model, optimizer, iteration, out):
    state_dict={}
    state_dict['model_state']=model.state_dict()
    state_dict['optimizer_state']=optimizer.state_dict()
    state_dict['iteration']=iteration
    torch.save(state_dict,out)
