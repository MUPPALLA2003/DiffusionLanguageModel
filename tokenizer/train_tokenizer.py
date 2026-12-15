from datasets import load_dataset
from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders
import yaml 

def train_tokenizer(vocab_size:int,save_path:str):

    ds = load_dataset("roneneldan/TinyStories",split="train")

    def batch_iterator(batch_size:int = 1000):

        for i in range(0,len(ds),batch_size):

            yield ds[i : i + batch_size]["text"]

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>","[MASK]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    tokenizer.train_from_iterator(batch_iterator(),trainer=trainer,length=len(ds))
    tokenizer.save(save_path)

    print(f"Saved tokenizer to {save_path} | EOS ID: {tokenizer.token_to_id('<|endoftext|>')}")
    print("mask_id:", tokenizer.token_to_id("[MASK]"))

if __name__ == "__main__":

    with open("configs/config.yaml", "r") as f:

        cfg = yaml.safe_load(f)["tokenizer"]

        train_tokenizer(vocab_size=cfg["vocab_size"],save_path=cfg["path"])