from cs336_basics.transformer_lm import Transformer_lm
from cs336_basics.tokennizer import Tokennizer
from cs336_basics.adamw import AdamW
from cs336_basics.data_loading import data_loading_for_memmap
from cs336_basics.cross_entropy import Cross_entropy
from cs336_basics.save_checkpoint import save_checkpoint
from cs336_basics.load_checkpoint import load_checkpoint
from cs336_basics.learning_rate_schedule import learning_rate_schedule
from pathlib import Path
import torch
import wandb
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"
def readfile(path):
    with open(path,'r',encoding='utf-8') as f:
        content_str=f.read()
    content=eval(content_str)
    return content

print("")
vocab_path=r"/home/u-chenx/assignment1-basics/cs336_basics/train_vocab.txt"
merges_path=r"/home/u-chenx/assignment1-basics/cs336_basics/train_merges.txt"
context_length=256
max_seq_len=1024
batch_size=128  
d_model=512
num_layers=4
num_heads=16
d_ff=1344
rope_theta=10000.0
T=10000
data_path=r"/home/u-chenx/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt"


vocab = readfile(vocab_path)
vocab_size = len(vocab)
merges = readfile(merges_path)
speicial_tokens = ["<|endoftext|>"]
tokennizer = Tokennizer(vocab, merges, speicial_tokens)
# 仅创建模型结构；解码时需 load_checkpoint 加载权重
transformer_lm = Transformer_lm(vocab_size, max_seq_len, d_model, num_layers, num_heads, d_ff, rope_theta)
transformer_lm = transformer_lm.to(device)

if __name__ == "__main__":
    wandb.init(project="cs336_assignment1",name="training_together",mode='offline') # 使用offline模式，不会上传数据到wandb
    binary_path = Path(r"/home/u-chenx/assignment1-basics/cs336_basics/tmp_data.bin")
    if binary_path.exists():
        print("tmp_data.bin 已存在，跳过编码步骤")
    else:
        print("tmp_data.bin 不存在，开始编码（多进程）...")
        ids = tokennizer.encode_with_multiprocess(data_path)
        data_array = np.array(ids, dtype=np.int32)
        data_array.tofile(str(binary_path))
    data = np.memmap(str(binary_path), dtype=np.int32, mode="r")

    cross_entropy = Cross_entropy()

    LR_MIN = 1e-5
    LR_MAX = 3e-4
    WARMUP_STEPS = 1000
    COSINE_END_STEP = T
    WEIGHT_DECAY = 0.01
    BETA1, BETA2 = 0.9, 0.999
    EPS = 1e-8
    opt = AdamW(
        transformer_lm.parameters(),
        lr=LR_MAX,
        weight_decay=WEIGHT_DECAY,
        betas=(BETA1, BETA2),
        eps=EPS,
    )


    print("输入0选择重新开始训练，输入1选择继续训练")
    choice = int(input())
    if choice == 0:
        for t in range(T):
            for pg in opt.param_groups:
                pg["alpha"] = learning_rate_schedule(t, LR_MIN, LR_MAX, WARMUP_STEPS, COSINE_END_STEP)
            data_now = data_loading_for_memmap(data, batch_size, context_length, device)
            opt.zero_grad()
            output = transformer_lm.forward(data_now[0])
            loss = cross_entropy.forward(output, data_now[1])
            wandb.log({"epoch": t, "loss": loss.item()})
            print(f"t={t} loss={loss.item()}")
            loss.backward()
            opt.step()
            if t % 100 == 0:
                torch.cuda.empty_cache()
                save_checkpoint(transformer_lm, opt, t, r"/home/u-chenx/assignment1-basics/cs336_basics/checkpoint.pt")
    elif choice == 1:
        # 会载入/home/u-chenx/assignment1-basics/data/checkpoint.pt中的权重，并从checkpoint.pt中记录的迭代次数开始训练
        t_begin=load_checkpoint(r"/home/u-chenx/assignment1-basics/data/checkpoint.pt",transformer_lm,opt)
        for t in range(t_begin,T):
            for pg in opt.param_groups:
                pg["alpha"] = learning_rate_schedule(t, LR_MIN, LR_MAX, WARMUP_STEPS, COSINE_END_STEP)
            data_now = data_loading_for_memmap(data, batch_size, context_length, device)
            opt.zero_grad()
            output = transformer_lm.forward(data_now[0])
            loss = cross_entropy.forward(output, data_now[1])
            wandb.log({"epoch": t, "loss": loss.item()})
            print(f"t={t} loss={loss.item()}")
            loss.backward()
            opt.step()
            if t % 100 == 0:
                torch.cuda.empty_cache()
                save_checkpoint(transformer_lm, opt, t, r"/home/u-chenx/assignment1-basics/cs336_basics/checkpoint.pt")