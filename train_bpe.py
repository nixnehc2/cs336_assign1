import os
from typing import BinaryIO
import regex as re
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


## Usage

def get_dict(result_queue,chunk,special_tokens):
    # Run pre-tokenization on your chunk and store the counts for each pre-token
    dict={}
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    chunks_without_special=chunk.split("|".join(special_tokens))
    for small_chunk in chunks_without_special:
        words=re.findall(PAT,small_chunk)
        for word in words:
            bytes_list=[bytes([b]) for b in word.encode('utf-8')]
            dict[tuple(bytes_list)]=dict.get(tuple(bytes_list),0)+1
    result_queue.put(dict)
    # print("!!!!!!!!")

def train_bpe(
        input_path:str,
        vocab_size:int,
        special_tokens:list[int]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    dict={}
    count={}
    count_set=SortedSet()
    vocab={}
    merges=[]
    occur_token={}

    for i in range(256):
        vocab[i]=bytes([i])
        #print(bytes([i]))

    tmp=256

    # input_path=input("input_path:")
    # vocab_size=input("vocab_size:")
    # special_tokens=input("special_tokens")
    special_tokens=['<|endoftext|>']

    for i in range(len(special_tokens)):
        vocab[tmp]=special_tokens[i].encode('utf-8')
        tmp=tmp+1

    with open(input_path, "rb") as f:
        num_processes = os.cpu_count()
        # print(num_processes)
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

        # The following is a serial implementation, but you can parallelize this
        # by sending each start/end pair to a set of processes.
        processes=[]
        result_queue=multiprocessing.Queue()
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
        #     get_dict(result_queue,chunk,special_tokens)
            p=multiprocessing.Process(target=get_dict,args=(result_queue,chunk,special_tokens))
            p.start()
            processes.append(p)

        # print("!!!")
        # # print(len(processes))

        # # for p in processes:
        # #     p.join()

        # # print("!!!")

        dicts=[]
        for _ in range(len(processes)):
            dicts.append(result_queue.get())

        for result_dict in dicts:
            for key,val in result_dict.items():
                dict[key]=dict.get(key,0)+val

        for key in dict:
                num=dict[key]
                for i in range(len(key)-1):
                    if((key[i],key[i+1]) in count):
                        count_set.remove((count[(key[i],key[i+1])],key[i],key[i+1]))
                    count[(key[i],key[i+1])]=count.get((key[i],key[i+1]),0)+num
                    count_set.add((count[(key[i],key[i+1])],key[i],key[i+1]))
                    if((key[i],key[i+1]) not in occur_token): 
                        occur_token[(key[i],key[i+1])]=set()
                    occur_token[(key[i],key[i+1])].add(key)


        for i in range(vocab_size-len(special_tokens)-256):
            
            max_pair=(count_set[-1][1],count_set[-1][2])

            vocab[tmp]=max_pair[0]+max_pair[1]
            tmp=tmp+1
            merges.append(max_pair)
            max_pair_token=occur_token[max_pair].copy()
            # print(max_pair)
            for key in max_pair_token:
                num=dict[key]
                for j in range(len(key)-1):
                    count_set.remove((count[(key[j],key[j+1])],key[j],key[j+1]))
                    count[(key[j],key[j+1])]=count.get((key[j],key[j+1]),0)-num
                    count_set.add((count[(key[j],key[j+1])],key[j],key[j+1]))
                    if(key in occur_token[(key[j],key[j+1])]):
                        occur_token[(key[j],key[j+1])].remove(key)

                tt=0
                new_key=[]
                while(tt<len(key)):
                    if(tt+1<len(key) and key[tt]==max_pair[0] and key[tt+1]==max_pair[1]):
                        new_key.append(max_pair[0]+max_pair[1])
                        tt=tt+2
                    else:
                        new_key.append(key[tt])
                        tt=tt+1

                del dict[key]
                dict[tuple(new_key)]=num

                for j in range(len(new_key)-1):
                    if((new_key[j],new_key[j+1]) in count):
                        count_set.remove((count[(new_key[j],new_key[j+1])],new_key[j],new_key[j+1]))
                    count[(new_key[j],new_key[j+1])]=count.get((new_key[j],new_key[j+1]),0)+num
                    count_set.add((count[(new_key[j],new_key[j+1])],new_key[j],new_key[j+1]))
                    if((new_key[j],new_key[j+1]) not in occur_token): 
                        occur_token[(new_key[j],new_key[j+1])]=set()
                    occur_token[(new_key[j],new_key[j+1])].add(tuple(new_key))


    return (vocab,merges)

if __name__ == "__main__":

    input_str="TinyStoriesV2-GPT4-train.txt"
    vocab_size=32000
    special_tokens=["<|endoftext|>"]
    vocab,merges=train_bpe(input_str,vocab_size,special_tokens)
    with open('train_vocab.txt',"w",encoding='utf-8') as f:
        print(vocab,file=f)
    with open('train_merges.txt','w',encoding='utf-8') as f:
        print(merges,file=f)