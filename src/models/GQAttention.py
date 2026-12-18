import torch
import torch.nn as nn
import torch.nn.functional as F
from .PositionalEmbeddings import precompute_rope_params,apply_rope
from typing import Optional

def repeat_kv(x:torch.Tensor,n_rep: int) -> torch.Tensor:

    if n_rep == 1:

        return x

    batch, n_kv_heads, seq_len, head_dim = x.shape

    return (
        x[:, :, None, :, :]
        .expand(batch, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(batch, n_kv_heads * n_rep, seq_len, head_dim)
    )
class GQAttentionLLaDA(nn.Module):
  
    def __init__(self,d_model:int,n_heads:int,max_seq_len:int,is_flash:bool,attn_drop:float,n_kv_heads:Optional[int] = None,rope_base:float = 500000.0):

        super().__init__()

        assert d_model % n_heads == 0

        n_kv_heads = n_kv_heads or n_heads

        assert n_heads % n_kv_heads == 0

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.is_flash = is_flash
        self.attn_drop = nn.Dropout(attn_drop)

        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        cos, sin = precompute_rope_params(self.head_dim, max_seq_len, rope_base)
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)

    def _attention(self,q:torch.Tensor,k:torch.Tensor,v:torch.Tensor) -> torch.Tensor:

        if self.is_flash:
        
            output = F.scaled_dot_product_attention(q,k,v,dropout_p=self.attn_drop.p if self.training else 0.0,is_causal=False)

            return output

        else:

            logits = q @ k.transpose(-2,-1)
            logits = logits / (self.head_dim ** 0.5)
            weights = torch.softmax(logits,dim=-1)
            weights = self.attn_drop(weights)
            output = weights @ v

            return output 

    def forward(self,x:torch.Tensor):
    
        batch,seq_len,_ = x.shape

        assert seq_len <= self.max_seq_len,(f"Sequence length ({seq_len}) exceeds max_seq_len ({self.max_seq_len}).")

        q = self.wq(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        cos = self.cos_cache[:seq_len]
        sin = self.sin_cache[:seq_len]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        output = self._attention(q,k,v)
        output = output.transpose(1,2).contiguous().view(batch,seq_len,self.d_model)

        return self.wo(output)