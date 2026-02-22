from typing import Iterable,Iterator
import regex as re
import os
from typing import BinaryIO
import multiprocessing
from sortedcontainers import SortedSet

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def get_tokens(process_id,result_queue,text,special_tokens):
    if(len(special_tokens)==0):
            texts=[text]
    else:
        escape_sptokens=[re.escape(t) for t in special_tokens]
        pattern = '(' + '|'.join(escape_sptokens) + ')'
        texts=re.split(pattern, text)
    texts_with_re=[]
    for text in texts:
        if(text in special_tokens):
            texts_with_re.append(text)
        else: 
            words=re.findall(Tokennizer.PAT,text)
            texts_with_re = texts_with_re + words
    result_queue.put((process_id,texts_with_re))


def _encode_chunk_to_ids(process_id, result_queue, chunk_text, merges, inv_vocab, special_tokens):
    """
    子进程 worker：对一块文本做完整 BPE（预分词 + 所有 merge），返回 token id 列表。
    主进程只做按序合并，不做任何 merge。
    """
    if len(special_tokens) == 0:
        texts_with_re = [chunk_text]
    else:
        escape_sptokens = [re.escape(t) for t in special_tokens]
        pattern = "(" + "|".join(escape_sptokens) + ")"
        texts = re.split(pattern, chunk_text)
        texts_with_re = []
        for t in texts:
            if t in special_tokens:
                texts_with_re.append(t)
            else:
                words = re.findall(Tokennizer.PAT, t)
                texts_with_re.extend(words)
    site = {}
    text_code = []
    for i in range(len(texts_with_re)):
        w = texts_with_re[i]
        if w in special_tokens:
            word = [w.encode("utf-8")]
        else:
            word = [bytes([b]) for b in w.encode("utf-8")]
        for j in range(len(word) - 1):
            key = (word[j], word[j + 1])
            if key not in site:
                site[key] = set()
            site[key].add(i)
        text_code.append(word)
    for pair in merges:
        current_site = set()
        if pair in site:
            current_site = site[pair].copy()
        for word_id in current_site:
            word = text_code[word_id]
            for j in range(len(word) - 1):
                key = (word[j], word[j + 1])
                if word_id in site[key]:
                    site[key].remove(word_id)
            tt = 0
            new_word = []
            while tt < len(word):
                if tt + 1 < len(word) and word[tt] == pair[0] and word[tt + 1] == pair[1]:
                    new_word.append(pair[0] + pair[1])
                    tt += 2
                else:
                    new_word.append(word[tt])
                    tt += 1
            text_code[word_id] = new_word
            for j in range(len(new_word) - 1):
                key = (new_word[j], new_word[j + 1])
                if key not in site:
                    site[key] = set()
                site[key].add(word_id)
    ids_list = []
    for word in text_code:
        for token in word:
            ids_list.append(inv_vocab[token])
    result_queue.put((process_id, ids_list))


class Tokennizer:
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    def __init__(self, vocab, merges, special_tokens=None):
        if(special_tokens==None):
            self.vocab=vocab
            self.inv_vocab={}
            for key in vocab:
                self.inv_vocab[vocab[key]]=key
            self.merges=merges
            self.special_tokens=[]
            return
        self.vocab=vocab
        self.inv_vocab={}
        self.merges=merges
        special_tokens=sorted(special_tokens,key=len,reverse=True)
        self.special_tokens=special_tokens
        # tmp=len(self.vocab)
        # for stoken in special_tokens:
        #     stoken_bytes=stoken.encode('utf-8')
        #     id=-1
        #     for key in self.vocab:
        #         if(self.vocab[key]==stoken_bytes):id=key
        #     if(id==-1):
        #         self.vocab[tmp]=stoken_bytes
        #         id=tmp
        #         tmp=tmp+1
        #     self.special_id[stoken]=id
        for key in vocab:
            self.inv_vocab[vocab[key]]=key

    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath,'r') as f:
            vocab=eval(f.read())
        with open(merges_filepath,'r') as f:
            merges=eval(f.read())
        return cls(vocab,merges,special_tokens)

    def encode(self,text: str) -> list[int]:
        return self.encode_small(text)

    def encode_small(self, text: str) -> list[int]:
        self.site={}
        texts=[]

        if(len(self.special_tokens)==0):
            texts=[text]
        else:
            escape_sptokens=[re.escape(t) for t in self.special_tokens]
            pattern = '(' + '|'.join(escape_sptokens) + ')'
            texts=re.split(pattern, text)
        # print('--------------------------------')
        texts_with_re=[]
        for text in texts:
            if(text in self.special_tokens):
                texts_with_re.append(text)
            else: 
                words=re.findall(Tokennizer.PAT,text)
                texts_with_re = texts_with_re + words
        # print('--------------------------------')
        text_code=[]
        for i in range(len(texts_with_re)):
            if(texts_with_re[i] in self.special_tokens):
                word=[bytes(texts_with_re[i].encode('utf-8'))]
            else:
                word=[bytes([b]) for b in texts_with_re[i].encode('utf-8')]
            for j in range(len(word)-1):
                if((word[j],word[j+1]) not in self.site):
                    self.site[word[j],word[j+1]]=set()
                self.site[(word[j],word[j+1])].add(i)
            text_code.append(word)
        # print('--------------------------------')
        for pair in self.merges:
            current_site=set()
            if(pair in self.site):
                current_site=self.site[pair].copy()
            for word_id in current_site:
                word=text_code[word_id]

                for j in range(len(word)-1):
                    if(word_id in self.site[(word[j],word[j+1])]):
                        self.site[(word[j],word[j+1])].remove(word_id)

                tt=0
                new_word=[]
                while(tt<len(word)):
                    if(tt+1<len(word) and word[tt]==pair[0] and word[tt+1]==pair[1]):
                        new_word.append(pair[0]+pair[1])
                        tt=tt+2
                    else:
                        new_word.append(word[tt])
                        tt=tt+1

                text_code[word_id]=new_word
                
                for j in range(len(new_word)-1):
                    if((new_word[j],new_word[j+1]) not in self.site):
                        self.site[(new_word[j],new_word[j+1])]=set()
                    self.site[(new_word[j],new_word[j+1])].add(word_id)
        # print('--------------------------------')
        ans=[]
        for word in text_code:
            for token in word:
                ans.append(self.inv_vocab[token])
        return ans

    def encode_with_multiprocess(self, input_path):
        """多进程编码：每个子进程对一块文本做完整 BPE 编码并返回 id 列表，主进程只按序拼接。"""
        with open(input_path, "rb") as f:
            num_processes = os.cpu_count()
            boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
            processes = []
            result_queue = multiprocessing.Queue()
            for process_id, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
                f.seek(start)
                chunk = f.read(end - start).decode("utf-8", errors="ignore")
                p = multiprocessing.Process(
                    target=_encode_chunk_to_ids,
                    args=(process_id, result_queue, chunk, self.merges, self.inv_vocab, self.special_tokens),
                )
                p.start()
                processes.append(p)
            result_dict = {}
            for _ in range(len(processes)):
                process_id, ids_list = result_queue.get()
                result_dict[process_id] = ids_list
            for p in processes:
                p.join()
            ans = []
            for process_id in range(len(processes)):
                ans.extend(result_dict[process_id])
            return ans

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            ids=self.encode_small(text)
            for id in ids:
                yield id

    def decode(self, ids: list[int]) -> str:
        ans=b""
        for id in ids:
            if(type(id)==int):
                ans=ans+self.vocab[id]
            else:
                for t in id:
                    ans=ans+self.vocab[t]
        return ans.decode('utf-8',errors='replace')
    
if __name__=="__main__":
    tokennizer=Tokennizer.from_files(Tokennizer,r'/home/u-chenx/assignment1-basics/cs336_basics/train_vocab.txt',r'/home/u-chenx/assignment1-basics/cs336_basics/train_merges.txt',["<|endoftext|>"])
    with open(r'/home/u-chenx/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt','r',encoding='utf-8')as f:
        text=f.read()
        a=tokennizer.encode(text)
    with open("token_data1.txt","w")as f:
        print(a,file=f)