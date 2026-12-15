import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class TinyStoriesDataset(Dataset):

    def __init__(self,path:str,seq_len:int):

        self.data = np.memmap(path,dtype=np.uint16,mode="r")
        self.seq_len = seq_len

    def __len__(self):

        return len(self.data)  // self.seq_len

    def __getitem__(self,index):

        s = index * self.seq_len
        chunk = torch.from_numpy(self.data[s : s + self.seq_len].astype(np.int64))

        return chunk           

def get_loader(path,seq_len,batch_size,shuffle=True):

    return DataLoader(TinyStoriesDataset(path,seq_len),
                      batch_size=batch_size,shuffle=shuffle,
                      num_workers=2,pin_memory=True,drop_last=True)