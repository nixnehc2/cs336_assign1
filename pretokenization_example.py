import os
from typing import BinaryIO
import regex as re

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

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
dict={}
count={}
vocab={}
merges=[]

for i in range(256):
    vocab[i]=bytes([i])
    #print(bytes([i]))

tmp=256

# input_path=input("input_path:")
# vocab_size=input("vocab_size:")
# special_tokens=input("special_tokens")
vocab_size=280
special_tokens=['<|endoftext|>']

for i in range(len(special_tokens)):
    vocab[tmp]=special_tokens[i].encode('utf-8')
    tmp=tmp+1

with open("TinyStoriesV2-GPT4-valid.txt", "rb") as f:
    num_processes = 4
    boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    # The following is a serial implementation, but you can parallelize this
    # by sending each start/end pair to a set of processes.
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        # Run pre-tokenization on your chunk and store the counts for each pre-token
        chunks_without_special=chunk.split("l".join(special_tokens))
        for small_chunk in chunks_without_special:
            words=re.findall(PAT,small_chunk)
            for word in words:
                bytes_list=list(word.encode('utf-8'))
                dict[tuple(bytes_list)]=dict.get(tuple(bytes_list),0)+1



    for i in range(vocab_size-len(special_tokens)-256):
        count.clear()
        for key in dict:
            num=dict[key]
            for i in range(len(key)-1):
                count[(key[i],key[i+1])]=count.get((key[i],key[i+1]),0)+num
        
        max_pair=(-1,-1)
        for key in count:
            if(max_pair==(-1,-1)):
                max_pair=key
            elif(count[key]>count[max_pair]):
                max_pair=key
            elif(count[key]==count[max_pair] and key>max_pair):
                max_pair=key

        vocab[tmp]=vocab[max_pair[0]]+vocab[max_pair[1]]
        tmp=tmp+1
        merges.append(max_pair)

        dict1={}
        for key in dict:
            tt=0
            new_key=[]
            while(tt<len(key)):
                if(tt+1<len(key) and key[tt]==max_pair[0] and key[tt+1]==max_pair[1]):
                    new_key.append(max_pair[0]+max_pair[1])
                    tt=tt+2
                else:
                    new_key.append(key[tt])
                    tt=tt+1
            dict1[tuple(new_key)]=dict[key]
        dict=dict1



for key in vocab:
    print(f"{key} : {vocab[key]}")


print(merges)