import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer
import yaml
from tqdm import tqdm
import os

def load_tokenizer_file(file_path:str):

    tok = Tokenizer.from_file(file_path)
    eos_id = tok.token_to_id("<|endoftext|>")

    return tok,eos_id

def prepare(file_path:str,split:str,out_path:str,batch_size:int=1000):

    ds = load_dataset("roneneldan/TinyStories",split=split)
    text = ds["text"]
    os.makedirs(os.path.dirname(out_path),exist_ok=True)

    tokenizer,eos_id = load_tokenizer_file(file_path)
    print("Encoding data started")

    with open(out_path,"wb") as f:

        for i in tqdm(range(0,len(text),batch_size),desc=f"Tokenizing {split}"):

            batch_ids = []

            for enc in tokenizer.encode_batch(text[i : i + batch_size]):

                batch_ids.extend(enc.ids)
                batch_ids.append(eos_id)   
                        
            np.array(batch_ids, dtype=np.uint16).tofile(f)


    print(f"{out_path}: {os.path.getsize(out_path) // 2:,} tokens")

if __name__ == "__main__":

    with open("configs/config.yaml", "r") as f:
    
            cfg = yaml.safe_load(f)

    prepare(cfg["tokenizer"]["path"],"train",cfg["data"]["train_path"])
    prepare(cfg["tokenizer"]["path"],"validation",cfg["data"]["validation_path"])