from .transformer_lm import Transformer_lm
from .tokennizer import Tokennizer
from .adamw import AdamW
from .tokennizer import Tokennizer
from .data_loading import data_loading_for_memmap
from .cross_entropy import Cross_entropy
from pathlib import Path
import numpy as np

def readfile(path):
    with open(path,'r',encoding='utf-8') as f:
        content_str=f.read()
    content=eval(content_str)
    return content

vocab_path=r"/home/u-chenx/assignment1-basics/cs336_basics/train_vocab.txt"
merges_path=r"/home/u-chenx/assignment1-basics/cs336_basics/train_merges.txt"
data_path=r"/home/u-chenx/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt"


with open(data_path,'r',encoding='utf-8') as f:
    data_text=f.read()

vocab=readfile(vocab_path)
vocab_size=len(vocab)
merges=readfile(merges_path)
speicial_tokens=['<|endoftext|>']
tokennizer=Tokennizer(vocab,merges,speicial_tokens)

print('pass 1')

data_tot=tokennizer.encode(data_text)
print('pass 1.1')
data_array = np.array(data_tot, dtype=np.int32)
binary_path = 'tmp_data.bin'
data_array.tofile(binary_path)  # 二进制保存
print('pass 1.2')
