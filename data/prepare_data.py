import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer
import yaml
from tqdm import tqdm

def load_tokenizer_file(file_path:str):

    tok = Tokenizer.from_file(file_path)
    eos_id = tok.token_to_id("<|endoftext|>")

    return tok,eos_id

def prepare(file_path:str,split:str,out_path:str):

    ds = load_dataset("roneneldan/TinyStories",split=split)
    ids = []

    tokenizer,eos_id = load_tokenizer_file(file_path)
    print("Encoding data started")

    for ex in tqdm(ds,desc=f"Tokenizing {split}"):

        ids.extend(tokenizer.encode(ex["text"]).ids)
        ids.append(eos_id)
                             
    np.array(ids,dtype=np.uint16).tofile(out_path)

    print(f"{out_path}:{len(ids):,} tokens")

if __name__ == "__main__":

    with open("configs/config.yaml", "r") as f:
    
            cfg = yaml.safe_load(f)

    prepare(cfg["tokenizer"]["path"],"train",cfg["data"]["train_path"])
    prepare(cfg["tokenizer"]["path"],"validation",cfg["data"]["validation_path"])