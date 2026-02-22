from cs336_basics.transformer_lm import Transformer_lm
from cs336_basics.tokennizer import Tokennizer
from cs336_basics.load_checkpoint import load_checkpoint
from cs336_basics.training_together import max_seq_len, tokennizer, transformer_lm
import torch
import random

p=3.0

def decode(transformer_lm,tokennizer,input_path):
    input_data=tokennizer.encode_with_multiprocess(input_path)
    while len(input_data) < max_seq_len:
        seq_len = len(input_data)
        predict_data = transformer_lm.forward(torch.tensor(input_data))
        predict_data = predict_data[seq_len - 1]
        predict_data = predict_data - torch.max(predict_data, dim=-1, keepdim=True).values
        predict_data=torch.exp(predict_data)
        predict_data = predict_data.tolist()
        for i in range(len(predict_data)):
            predict_data[i] = (i, predict_data[i])
        predict_data=sorted(predict_data,key=lambda x:x[1],reverse=True)
        sum=0.0
        for x in predict_data:
            sum=sum+x[1]
            if(sum>p):
                break
        sample_rand=random.random()
        for x in predict_data:
            sample_rand=sample_rand-x[1]/sum
            if(sample_rand<0):
                input_data.append(x[0])
                break
        if(tokennizer.decode([input_data[-1]])=='<|endoftext|>'):
            break
    return tokennizer.decode(input_data)


if __name__ == "__main__":
    src=r"/home/u-chenx/assignment1-basics/data/checkpoint.pt"
    state_dict=torch.load(src)
    transformer_lm.load_state_dict(state_dict['model_state'])
    input_path=r"/home/u-chenx/assignment1-basics/data/prompt.txt"
    print(decode(transformer_lm,tokennizer,input_path))