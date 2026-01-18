"""
GPT model (rewrite, a lot simpler)
Notable features:
- rotary embeddings (and no positional embeddings)
- QK norm
- untied weights for token embedding and lm_head
- relu^2 activation in MLP
- norm after token embedding
- no learnable params in rmsnorm
- no bias in linear layers
- Multi-head Latent Attention (MLA) (DeepSeek-V2) with decoupled RoPE (no caching yet)
"""

import math
from functools import partial
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import get_dist_info, print0
from nanochat.muon import Muon, DistMuon
from nanochat.adamw import DistAdamW

@dataclass
class GPTConfig:
    sequence_len: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 6
    n_embd: int = 768
    # MLA / RoPE
    # If blank, defaults are derived from n_embd / n_head following DeepSeek-V2-style ratios.
    mla_kv_latent_dim: int | None = None  # d_c (KV latent)
    mla_q_latent_dim: int | None = None   # d_c' (Q latent)
    rope_dim: int | None = None           # d_h^R (decoupled RoPE per head)

    def get_head_dim(self) -> int:
        head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        return head_dim

    def get_rope_dim(self) -> int:
        """
        Return the effective RoPE dimension (d_h^R) per head.

        If `self.rope_dim` is None, default to min(64, head_dim) (computed from
        n_embd/n_head) and round down to an even number (required for rotary
        pairwise rotation).
        """
        head_dim = self.get_head_dim()
        rope_dim = self.rope_dim
        if rope_dim is None:
            rope_dim = min(64, head_dim)
        rope_dim = (rope_dim // 2) * 2  # must be even for RoPE pairing
        assert rope_dim > 0, "rope_dim must be > 0"
        return rope_dim

    def get_mla_kv_latent_dim(self) -> int:
        """
        Return the effective MLA KV latent dimension (d_c).

        If `self.mla_kv_latent_dim` is None, default to DeepSeek-V2-style sizing:
        use d_c=512 for large models and scale down for small models.
        """
        kv_latent_dim = self.mla_kv_latent_dim
        if kv_latent_dim is None:
            kv_latent_dim = min(512, max(64, self.n_embd // 4))
        return kv_latent_dim

    def get_mla_q_latent_dim(self) -> int:
        """
        Return the effective MLA Q latent dimension (d_c').

        If `self.mla_q_latent_dim` is None, default to DeepSeek-V2-style sizing:
        use d_c'=1536 and d_c'=3*d_c, capped by model dim.
        """
        q_latent_dim = self.mla_q_latent_dim
        if q_latent_dim is None:
            q_latent_dim = min(self.n_embd, min(1536, self.get_mla_kv_latent_dim() * 3))
        return q_latent_dim


def norm(x):
    # Purely functional rmsnorm with no learnable params
    return F.rms_norm(x, (x.size(-1),))


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:] # split up last dim into two halves
    y1 = x1 * cos + x2 * sin # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)

class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.get_head_dim()
        self.kv_latent_dim = config.get_mla_kv_latent_dim()
        self.q_latent_dim = config.get_mla_q_latent_dim()
        self.rope_dim = config.get_rope_dim()

        self.w_dq = nn.Linear(self.n_embd, self.q_latent_dim, bias=False)
        self.w_uq = nn.Linear(self.q_latent_dim, self.n_head * self.head_dim, bias=False)       # q^C
        self.w_qr = nn.Linear(self.q_latent_dim, self.n_head * self.rope_dim, bias=False)       # q^R (per head)
        self.w_dkv = nn.Linear(self.n_embd, self.kv_latent_dim, bias=False)
        self.w_uk = nn.Linear(self.kv_latent_dim, self.n_head * self.head_dim, bias=False)      # k^C
        self.w_uv = nn.Linear(self.kv_latent_dim, self.n_head * self.head_dim, bias=False)      # v^C
        self.w_kr = nn.Linear(self.n_embd, self.rope_dim, bias=False)                            # k^R (shared)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.w_qk_absorbed = None
        self.w_vo_absorbed = None
        self.w_uk_qform = None

    @torch.inference_mode()
    def prepare_for_inference(self):
        w_uq = self.w_uq.weight.view(self.n_head, self.head_dim, self.q_latent_dim)
        w_uk = self.w_uk.weight.view(self.n_head, self.head_dim, self.kv_latent_dim)
        w_uv = self.w_uv.weight.view(self.n_head, self.head_dim, self.kv_latent_dim)
        w_o_t = self.c_proj.weight.t().view(self.n_embd, self.n_head, self.head_dim)
        self.w_qk_absorbed = torch.einsum("hdq,hdc->hqc", w_uq, w_uk)
        self.w_vo_absorbed = torch.einsum("hkd,mhd->hkm", w_uv.transpose(1, 2), w_o_t)
        self.w_uk_qform = torch.einsum("hdk,hdl->hkl", w_uk, w_uk)

    def forward(self, x, cos_sin, kv_cache):
        B, T, C = x.size()
        qk_dim = self.head_dim + self.rope_dim

        # Query path: x -> q_latent -> (q_content, q_rope)
        q_latent = self.w_dq(x)  # (B, T, d_c')
        q_content = self.w_uq(q_latent).view(B, T, self.n_head, self.head_dim)  # (B, T, H, d_h)
        q_rope = self.w_qr(q_latent).view(B, T, self.n_head, self.rope_dim)     # (B, T, H, d_h^R)

        # Key/Value path: x -> kv_latent -> (k_content, v_content)
        kv_latent = self.w_dkv(x)  # (B, T, d_c)

        # Apply RoPE only on the RoPE subspace (q_rope, k_rope).
        cos, sin = cos_sin
        q_rope = apply_rotary_emb(q_rope, cos, sin)

        # Final Q used for attention is concatenation: [content ; rope].
        q = torch.cat([q_content, q_rope], dim=-1)  # (B, T, H, d_h + d_h^R)

        # Decoupled RoPE key: x -> k_rope (shared across heads), apply RoPE at current positions
        k_rope_new = self.w_kr(x).view(B, T, 1, self.rope_dim)  # (B, T, 1, d_h^R)
        k_rope_new = apply_rotary_emb(k_rope_new, cos, sin).view(B, T, self.rope_dim)  # (B, T, d_h^R)

        if kv_cache is None:
            # No cache: this chunk only.
            kv_latent_all, k_rope_all = kv_latent, k_rope_new
        else:
            # MLA cache: store compressed KV latent + RoPE key (shared across heads).
            # Cache expects k_rope to already have rotary applied at the correct positions.
            kv_latent_all, k_rope_all = kv_cache.insert_kv(self.layer_idx, kv_latent, k_rope_new)  # (B, S, d_c), (B, S, d_h^R)
        S = kv_latent_all.size(1)  # total KV sequence length (past + current chunk)

        if kv_cache is None:
            # Reconstruct full per-head K/V content on-the-fly from KV latent.
            k_content_all = self.w_uk(kv_latent_all).view(B, S, self.n_head, self.head_dim)  # (B, S, H, d_h)
            v_content_all = self.w_uv(kv_latent_all).view(B, S, self.n_head, self.head_dim)  # (B, S, H, d_h)

            # Expand shared k_rope across heads.
            k_rope_all = k_rope_all.view(B, S, 1, self.rope_dim).expand(-1, -1, self.n_head, -1)  # (B, S, H, d_h^R)
            k = torch.cat([k_content_all, k_rope_all], dim=-1)  # (B, S, H, d_h + d_h^R)

            # QK norm. This is not extrictly following the DeepSeek-V2 paper (but helps with stability).
            q = norm(q)
            k = norm(k)

            # Make head be a batch dimension: (B, T, H, D) -> (B, H, T, D)
            q = q.transpose(1, 2)                  # (B, H, T, Dq)
            k = k.transpose(1, 2)                  # (B, H, S, Dq)
            v = v_content_all.transpose(1, 2)      # (B, H, S, d_h)

            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            if (self.w_qk_absorbed is None or
                self.w_qk_absorbed.device != self.w_uq.weight.device or
                self.w_qk_absorbed.dtype != self.w_uq.weight.dtype):
                self.prepare_for_inference()

            # Content attention scores via absorbed matrix: (B, H, T, S)
            content_scores = torch.einsum("btq,hqc,bsc->bhts", q_latent, self.w_qk_absorbed, kv_latent_all)

            # RoPE attention scores: (B, H, T, S)
            q_rope_t = q_rope.transpose(1, 2)  # (B, H, T, d_h^R)
            k_rope_t = k_rope_all.view(B, S, 1, self.rope_dim).expand(-1, -1, self.n_head, -1).transpose(1, 2)
            rope_scores = torch.einsum("bhtd,bhsd->bhts", q_rope_t, k_rope_t)

            # QK norm: normalize scores using per-token rms of concatenated (content + rope).
            eps = 1e-6
            q_content_sq = q_content.pow(2).sum(-1)  # (B, T, H)
            q_rope_sq = q_rope.pow(2).sum(-1)        # (B, T, H)
            q_rms = torch.sqrt((q_content_sq + q_rope_sq) / qk_dim + eps).transpose(1, 2)  # (B, H, T)

            k_rope_sq = k_rope_all.pow(2).sum(-1, keepdim=True)  # (B, S, 1)
            k_content_sq = torch.einsum("bsk,hkl,bsl->bsh", kv_latent_all, self.w_uk_qform, kv_latent_all)
            k_rms = torch.sqrt((k_content_sq + k_rope_sq) / qk_dim + eps).transpose(1, 2)  # (B, H, S)

            denom = q_rms.unsqueeze(-1) * k_rms.unsqueeze(-2)
            scores = (content_scores + rope_scores) / denom

            # Scale by sqrt(d_h + d_h^R), matching scaled_dot_product_attention.
            scores = scores / math.sqrt(qk_dim)

            # Causal attention with KV cache (S = past + current).
            q_pos = (S - T) + torch.arange(T, device=scores.device)[:, None]  # (T, 1)
            k_pos = torch.arange(S, device=scores.device)[None, :]            # (1, S)
            attn_mask = k_pos <= q_pos                                        # (T, S)
            scores = scores.masked_fill(~attn_mask, float("-inf"))
            attn = F.softmax(scores.float(), dim=-1).to(kv_latent_all.dtype)

            # Output via absorbed projection: (B, T, n_embd)
            context_latent = torch.einsum("bhts,bsc->bhtc", attn, kv_latent_all)
            y = torch.einsum("bhtc,hcm->btm", context_latent, self.w_vo_absorbed)

        # Re-assemble the heads side by side and project back to residual stream
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, cos_sin, kv_cache):
        x = x + self.attn(norm(x), cos_sin, kv_cache)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__()
        self.config = config
        # For DDP, we want vocab_size divisible by world_size. Also, there are potential performance benefits, see:
        # https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} to be divisible by {pad_vocab_size_to}")
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layer)]),
        })
        self.lm_head = nn.Linear(config.n_embd, padded_vocab_size, bias=False)
        # To support meta device initialization, we init the rotary embeddings here, but it's just "fake" meta tensors only.
        # As for rotary_seq_len, these rotary embeddings are pretty small/cheap in memory,
        # so let's just over-compute them by 10X, but assert fail if we ever reach that amount.
        # In the future we can dynamically grow the cache, for now it's fine.
        self.rotary_seq_len = config.sequence_len * 10 # 10X over-compute should be enough, TODO make nicer?
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len)
        self.register_buffer("cos", cos, persistent=False) # persistent=False means it's not saved to the checkpoint
        self.register_buffer("sin", sin, persistent=False)

    def init_weights(self):
        """
        Initialize the full model in this one function for maximum clarity.

        wte (embedding):     normal, std=1.0
        lm_head:             normal, std=0.001
        for each block:
            attn.w_*:        uniform, std=1/sqrt(n_embd)  (MLA projections)
            attn.c_proj:     zeros
            mlp.c_fc:        uniform, std=1/sqrt(n_embd)
            mlp.c_proj:      zeros
        """

        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Transformer blocks: uniform init with bound = sqrt(3) * std (same standard deviation as normal)
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5 # sqrt(3) multiplier makes sure Uniform achieves the same std as Normal
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.w_dq.weight, -s, s) # weights use Uniform to avoid outliers
            torch.nn.init.uniform_(block.attn.w_uq.weight, -s, s)
            torch.nn.init.uniform_(block.attn.w_qr.weight, -s, s)
            torch.nn.init.uniform_(block.attn.w_dkv.weight, -s, s)
            torch.nn.init.uniform_(block.attn.w_uk.weight, -s, s)
            torch.nn.init.uniform_(block.attn.w_uv.weight, -s, s)
            torch.nn.init.uniform_(block.attn.w_kr.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight) # projections are zero
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)

        # Rotary embeddings
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len)
        self.cos, self.sin = cos, sin

        # Cast token embeddings to bf16: optimizer can tolerate it and it saves memory
        if self.get_device().type == "cuda":
            self.transformer.wte.to(dtype=torch.bfloat16)

    def _precompute_rotary_embeddings(self, seq_len, base=10000, device=None):
        # TODO: bump base theta more? e.g. 100K is more common more recently
        # autodetect the device from model embeddings
        if device is None:
            device = self.get_device()
        rope_dim = self.config.get_rope_dim()
        # stride the channels
        channel_range = torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / rope_dim))
        # stride the time steps
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        # calculate the rotation frequencies at each (time, channel) pair
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.bfloat16(), sin.bfloat16() # keep them in bfloat16
        cos, sin = cos[None, :, None, :], sin[None, :, None, :] # add batch and head dims for later broadcasting
        return cos, sin

    def get_device(self):
        return self.transformer.wte.weight.device

    def estimate_flops(self):
        """
        Return the estimated FLOPs per token for the model (forward + backward).
        Each matmul weight parameter contributes 2 FLOPs (multiply *, accumulate +) in forward, and 2X that in backward => 2+4=6.
        Cleanest explanation of this: https://medium.com/@dzmitrybahdanau/the-flops-calculus-of-language-model-training-3b19c1f025e4
        On top of that, the term 12 * l * h * q * t accounts for key @ query matmul flops inside attention.
        Ref: https://arxiv.org/abs/2204.02311 (PaLM paper).
        This is ~1% off from the exact formulas of Chinchilla paper, the difference is:
        - Chinchilla counts the embedding layer as flops (? weird, it's just a lookup => we ignore)
        - Chinchilla counts exp/sum/divide in attention softmax as flops (a little sus and very tiny => we ignore)
        """
        nparams = sum(p.numel() for p in self.parameters())
        nparams_embedding = self.transformer.wte.weight.numel()
        qk_dim = self.config.get_head_dim() + self.config.get_rope_dim()
        l = self.config.n_layer
        h = self.config.n_head
        q = qk_dim
        t = self.config.sequence_len
        num_flops_per_token = 6 * (nparams - nparams_embedding) + 12 * l * h * q * t
        return num_flops_per_token

    def num_scaling_params(self):
        """
        Return all of the parameters, same as Chinchilla paper.
        Kaplan et al. did not include embedding parameters and said that this led to cleaner scaling laws.
        But Kaplan et al. also had a bug in their results (as pointed out by Chinchilla).
        My own experiments in nanochat confirm the Chinchilla approach gives the much cleaner scaling law.
        Ref: https://arxiv.org/abs/2203.15556 (Chinchilla paper <- good).
        Ref: https://arxiv.org/abs/2001.08361 (Kaplan et al. original scaling laws paper <- bad)
        """
        nparams = sum(p.numel() for p in self.parameters())
        return nparams

    def setup_optimizers(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02, weight_decay=0.0, adam_betas=(0.8, 0.95)):
        model_dim = self.config.n_embd
        ddp, rank, local_rank, world_size = get_dist_info()
        # Separate out all parameters into 3 groups (matrix, embedding, lm_head)
        matrix_params = list(self.transformer.h.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        assert len(list(self.parameters())) == len(matrix_params) + len(embedding_params) + len(lm_head_params)
        # Create the AdamW optimizer for the embedding and lm_head
        # Scale the LR for the AdamW parameters by ∝1/√dmodel (having tuned the LRs for 768 dim model)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the LR for the AdamW parameters ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")
        adam_groups = [
            dict(params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale),
            dict(params=embedding_params, lr=embedding_lr * dmodel_lr_scale),
        ]
        adamw_kwargs = dict(betas=adam_betas, eps=1e-10, weight_decay=weight_decay)
        AdamWFactory = DistAdamW if ddp else partial(torch.optim.AdamW, fused=True)
        adamw_optimizer = AdamWFactory(adam_groups, **adamw_kwargs)
        # Create the Muon optimizer for the linear layers
        muon_kwargs = dict(lr=matrix_lr, momentum=0.95)
        MuonFactory = DistMuon if ddp else Muon
        muon_optimizer = MuonFactory(matrix_params, **muon_kwargs)
        # Combine them the two optimizers into one list
        optimizers = [adamw_optimizer, muon_optimizer]
        for opt in optimizers:
            for group in opt.param_groups:
                group["initial_lr"] = group["lr"]
        return optimizers

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean'):
        B, T = idx.size()

        # Grab the rotary embeddings for the current sequence length (they are of shape (1, seq_len, 1, head_dim/2))
        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == torch.bfloat16, "Rotary embeddings must be in bfloat16"
        # if kv cache exists, we need to offset the rotary embeddings to the current position in the cache
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T] # truncate cache to current sequence length

        # Forward the trunk of the Transformer
        x = self.transformer.wte(idx)
        x = norm(x)
        for block in self.transformer.h:
            x = block(x, cos_sin, kv_cache)
        x = norm(x)

        # Forward the lm_head (compute logits)
        softcap = 15 # smoothly cap the logits to the range [-softcap, softcap]
        logits = self.lm_head(x) # (B, T, padded_vocab_size) <- very big tensor, large amount of memory
        logits = logits[..., :self.config.vocab_size] # slice to remove padding
        logits = logits.float() # switch to fp32 for logit softcap and loss computation
        logits = softcap * torch.tanh(logits / softcap) # squash the logits

        if targets is not None:
            # training: given the targets, compute and return the loss
            # TODO experiment with chunked cross-entropy?
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
            return loss
        else:
            # inference: just return the logits directly
            return logits

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        """
        Naive autoregressive streaming inference.
        To make it super simple, let's assume:
        - batch size is 1
        - ids and the yielded tokens are simple Python lists and ints
        """
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device) # add batch dim
        for _ in range(max_tokens):
            logits = self.forward(ids) # (B, T, vocab_size)
            logits = logits[:, -1, :] # (B, vocab_size)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token
