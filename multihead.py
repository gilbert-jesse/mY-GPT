from tokenization import tokenizer
import torch
from head import Head
import torch.nn as nn
from torch.nn import functional as F

class MultiHeadAttention(nn.Module):
    """ multiple heads of self attention"""
    def __init__(self, n_heads, head_size, dropout, n_embd, block_size):
        
        super().__init__()
        self.head_size =  head_size
        self.n_embd = n_embd
        self.n_heads = n_heads
        self.embeds = nn.Linear(n_embd, 3 * (n_heads * head_size), bias=False)
        #self.heads = nn.ModuleList(Head(head_size, n_embd, block_size, dropout) for _ in range(n_heads))
        self.proj = nn.Linear(n_embd, n_embd)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def c_atten(self, x):
        qkv = self.embeds(x)
        B, T, _ = qkv.shape
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_size).transpose(1, 2)

        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5 # (B, n_heads, T, head_size) @ (B, n_heads, head_size, T) --> (B, n_heads, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, n_heads, T, T)
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        out = wei @ v # (B, n_heads, T, T) @ (B, n_heads, T, head_size) --> (B, n_heads, T, head_size)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_size)
        return out

    def forward(self, x):
        out = self.c_atten(x)
        out = self.proj(out)
        out = self.dropout(out)
        return out
