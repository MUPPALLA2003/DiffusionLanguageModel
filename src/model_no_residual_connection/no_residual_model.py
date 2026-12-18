import torch
import torch.nn as nn
from typing import Optional
from src.models.InputEmbeddings import Embeddings
from .no_residual_encoder import EncoderLayer
from src.models.RMSNorm import RMSNorm

class LLadaModel(nn.Module):

    def __init__(self,vocab_size:int,max_time_steps:int,multiple_of:int,d_model:int,n_heads:int,max_seq_len:int,is_flash:bool,n_layers:int,attn_drop:float,n_kv_heads:Optional[int] = None,rope_base:float = 500000.0,weight_tying:bool=True) -> None:

        super().__init__()

        self.input_embeddings = Embeddings(vocab_size,d_model,max_time_steps)
        self.encoder_layers = nn.ModuleList(EncoderLayer(multiple_of,d_model,n_heads,max_seq_len,is_flash,attn_drop,n_kv_heads,rope_base) for _ in range(n_layers))
        self.final_norm = RMSNorm(d_model)
        self.proj_head = nn.Linear(d_model,vocab_size)
        self.max_seq_len = max_seq_len

        if weight_tying:

            self.proj_head.weight = self.input_embeddings.embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self,module:nn.Module) -> None:

        if isinstance(module,nn.Linear):

            nn.init.normal_(module.weight,mean=0.0,std=0.02)

        elif isinstance(module,nn.Embedding):

            nn.init.normal_(module.weight,mean=0.0,std=0.02)    

    def forward(self,input_ids:torch.Tensor,time_step:torch.Tensor) -> torch.Tensor:

        batch_size, seq_len = input_ids.shape

        assert seq_len <= self.max_seq_len,f"Sequence length ({seq_len}) exceeds max_seq_len ({self.max_seq_len})."
        
        assert time_step.shape[0] == batch_size,"timestep batch size must match input_ids."

        x = self.input_embeddings(input_ids,time_step)

        for layer in self.encoder_layers:

            x = layer(x)

        x = self.final_norm(x)
        logits = self.proj_head(x)

        return logits