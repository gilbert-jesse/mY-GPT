from multihead import MultiHeadAttention
from Feed_Forward import FeedForward
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, n_head, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.self_atten = MultiHeadAttention(n_head, head_size, dropout, n_embd, block_size)
        self.feedfwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)


    def forward(self, x):
        x = x + self.self_atten(self.ln1(x))
        x = x + self.feedfwd(self.ln2(x))
        return x