import torch
import torch.nn as nn
from src.models.GQAttention import GQAttentionLLaDA
from src.models.FeedForward import FeedForward
from src.models.RMSNorm import RMSNorm
from typing import Optional

class EncoderLayer(nn.Module):

    def __init__(self,multiple_of:int,d_model:int,n_heads:int,max_seq_len:int,is_flash:bool,attn_drop:float,n_kv_heads:Optional[int] = None,rope_base:float = 500000.0) -> None:
    
        super().__init__()
    
        self.attentention = GQAttentionLLaDA(d_model,n_heads,max_seq_len,is_flash,attn_drop,n_kv_heads,rope_base)
        self.ffn = FeedForward(d_model,multiple_of)
        self.attn_norm = RMSNorm(d_model)
        self.ffn_norm = RMSNorm(d_model)
    
    def forward(self,x:torch.Tensor) -> torch.Tensor:
           
        x = self.attentention(self.attn_norm(x))
        x = self.ffn(self.ffn_norm(x))
    
        return x  

