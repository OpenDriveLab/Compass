"""Single-sample MoT: causal prefill, full GEN attention and cached QA continuation."""

from dataclasses import dataclass

import torch
from flash_attn import flash_attn_func

from Compass.compass.model.mot.unified_mot import apply_rope


@dataclass
class LayerKV:
    key: torch.Tensor
    value: torch.Tensor
    gen_key: torch.Tensor | None = None


def rope(model, positions, dtype):
    return tuple(x.transpose(0, 1) for x in model.rotary_emb(positions.unsqueeze(1), dtype))


def attend(q, k, v, causal):
    # FlashAttention >= 2.1 aligns the causal mask at the bottom right for cached suffixes.
    return flash_attn_func(q[None], k[None], v[None], causal=causal)[0].flatten(1)


def reason(model, x, positions, past=None, static=None):
    """First pass builds both views of K. Suffix calls extend only the causal view."""
    cos, sin = rope(model, positions, x.dtype)
    cache = []
    for i, layer in enumerate(model.layers):
        a = layer.self_attn
        h = layer.input_layernorm(x)
        shape = (-1, a.num_key_value_heads, a.head_dim)
        raw = a.k_proj(h).view(shape)
        q = apply_rope(a.q_proj(h).view(-1, a.num_attention_heads, a.head_dim), cos, sin)
        k, v = apply_rope(raw, cos, sin), a.v_proj(h).view(shape)
        gen_key = None
        if static is not None:
            out = static.attention(i, q, k, v)
        elif past is None:
            gen_key = apply_rope(a.k_norm_und_for_gen(raw), cos, sin)
        else:
            k = torch.cat((past[i].key, k))
            v = torch.cat((past[i].value, v))
        if static is None:
            cache.append(LayerKV(k, v, gen_key))
            out = attend(q, k, v, True)
        x = x + a.o_proj(out)
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return model.norm(x), cache


def generate(model, x, rotation, static):
    for i, layer in enumerate(model.layers):
        a = layer.self_attn
        q, k, v = a.gen_qkv(layer.input_layernorm_moe_gen(x), *rotation)
        out = static.attention(i, q, k, v)
        x = x + a.o_proj_moe_gen(out)
        x = x + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(x))
    return model.norm_moe_gen(x)
