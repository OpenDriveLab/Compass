"""CUDA graph slots for the two CFG branches and single-token QA decode."""

import torch
from flash_attn import flash_attn_varlen_func

from Compass.compass.inference.cache import generate, reason


class Graph:
    """Keep tensor addresses fixed; only the visible KV length and write positions change."""

    def __init__(self, lm, cache, capacity, rotation):
        self.lm = lm
        self.capacity = capacity
        like = cache[0].key
        self.k = like.new_empty(len(cache), capacity, *like.shape[1:])
        self.v = torch.empty_like(self.k)
        self.decode = rotation is None
        n = 1 if self.decode else len(rotation[0])
        self.cu_q = torch.tensor([0, n], dtype=torch.int32, device=like.device)
        self.cu_k = torch.empty_like(self.cu_q)
        self.indices = torch.arange(n, device=like.device)
        self.write = torch.empty_like(self.indices)
        if self.decode:
            self.token = torch.zeros_like(self.indices)
            self.pos = torch.zeros((3, 1), device=like.device)
        else:
            self.rotation = tuple(torch.empty_like(t) for t in rotation)
            self.x = like.new_zeros(n, lm.model.embed_tokens.embedding_dim)
        self.graph = None

    def attention(self, i, q, k, v):
        self.k[i].index_copy_(0, self.write, k)
        self.v[i].index_copy_(0, self.write, v)
        # GEN sees the entire sample; a single causal QA query sees every key through itself.
        out = flash_attn_varlen_func(q, self.k[i], self.v[i], self.cu_q, self.cu_k,
                                    len(self.write), self.capacity, causal=False)
        return out.flatten(1)

    def forward(self):
        if self.decode:
            x = self.lm.model.embed_tokens(self.token)
            hidden, _ = reason(self.lm.model, x, self.pos, static=self)
            return self.lm.lm_head(hidden).argmax(-1)
        return generate(self.lm.model, self.x, self.rotation, static=self)

    def load(self, cache, rotation):
        length = len(cache[0].key)
        for i, kv in enumerate(cache):
            self.k[i, :length].copy_(kv.key if self.decode else kv.gen_key)
            self.v[i, :length].copy_(kv.value)
        self.cu_k.copy_(self.cu_q)
        self.cu_k[1].add_(length)
        torch.add(self.indices, length, out=self.write)
        if not self.decode:
            for buf, t in zip(self.rotation, rotation, strict=True):
                buf.copy_(t)
        if self.graph is None:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self.forward()
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.forward()

    def denoise(self, x):
        self.x.copy_(x)
        self.graph.replay()
        return self.out

    def next_token(self, token, pos):
        self.token.copy_(token)
        self.pos.copy_(pos)
        self.graph.replay()
        self.write.add_(1)
        self.cu_k[1].add_(1)
        return self.out


class Graphs:
    def __init__(self, lm):
        self.lm = lm
        self.slots = {}

    def ready(self, slot, length):
        return slot in self.slots and self.slots[slot].capacity >= length

    def prepare(self, slot, cache, rotation=None, max_tokens=64):
        need = len(cache[0].key) + (max_tokens if rotation is None else len(rotation[0]))
        graph = self.slots.get(slot)
        if not self.ready(slot, need):
            capacity = max(2048, 1 << (need - 1).bit_length())
            graph = Graph(self.lm, cache, capacity, rotation)
        graph.load(cache, rotation)
        self.slots[slot] = graph
        return graph
