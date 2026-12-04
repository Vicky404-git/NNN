#!/usr/bin/env python3
"""Train Neurvana in PyTorch (with BitNet STE) and export to binary .nnn format."""
import argparse
import math
import random
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ByteBPETokenizer:
    def __init__(self):
        self.merges = []
        self.vocab = [bytes([i]) for i in range(256)]

    @staticmethod
    def _apply_merge(ids, left, right, new_id):
        out = []
        i = 0
        n = len(ids)
        while i < n:
            if i + 1 < n and ids[i] == left and ids[i + 1] == right:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def train(self, text: str, num_merges: int):
        ids = list(text.encode("utf-8"))
        for _ in range(num_merges):
            if len(ids) < 2:
                break
            counts = {}
            best_pair, max_count = None, 0
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                c = counts.get(pair, 0) + 1
                counts[pair] = c
                if c > max_count:
                    max_count = c
                    best_pair = pair
            if max_count < 2:
                break
            left, right = best_pair
            new_id = len(self.vocab)
            self.merges.append((left, right, new_id))
            self.vocab.append(self.vocab[left] + self.vocab[right])
            ids = self._apply_merge(ids, left, right, new_id)

    def encode(self, text: str):
        ids = list(text.encode("utf-8"))
        for left, right, new_id in self.merges:
            ids = self._apply_merge(ids, left, right, new_id)
        return ids


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, d_model))
        self.eps = eps

    def forward(self, x):
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * inv_rms) * self.gamma


def apply_rope(x: torch.Tensor) -> torch.Tensor:
    _, T, D = x.shape
    half = D // 2
    pos = torch.arange(T, device=x.device, dtype=x.dtype).unsqueeze(1)
    p = torch.arange(half, device=x.device, dtype=x.dtype).unsqueeze(0)
    freqs = 10000.0 ** (-2.0 * p / D)
    angles = pos * freqs
    c = torch.cos(angles).unsqueeze(0)
    s = torch.sin(angles).unsqueeze(0)
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out


class BitLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features) * 0.2)

    def forward(self, x):
        gamma = self.weight.abs().mean().clamp(min=1e-8)
        w_scaled = self.weight / gamma
        w_q = torch.zeros_like(w_scaled)
        w_q = torch.where(w_scaled >= 0.5, torch.ones_like(w_q), w_q)
        w_q = torch.where(w_scaled <= -0.5, -torch.ones_like(w_q), w_q)
        w_eff = (w_q * gamma - self.weight).detach() + self.weight
        return x @ w_eff


class NeurvanaSLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, hidden_dim: int):
        super().__init__()
        self.d_model = d_model
        self.W_tok = nn.Parameter(torch.randn(vocab_size, d_model) * 0.1)
        self.rms1 = RMSNorm(d_model)
        self.Wq = nn.Parameter(torch.randn(d_model, d_model) * 0.15)
        self.Wk = nn.Parameter(torch.randn(d_model, d_model) * 0.15)
        self.Wv = nn.Parameter(torch.randn(d_model, d_model) * 0.15)
        self.rms2 = RMSNorm(d_model)
        self.W1 = BitLinear(d_model, hidden_dim)
        self.W2 = BitLinear(hidden_dim, d_model)
        self.W_head = nn.Parameter(torch.randn(d_model, vocab_size) * 0.1)
        self.b_head = nn.Parameter(torch.zeros(1, vocab_size))

    def forward(self, idx):
        _, T = idx.shape
        x0 = self.W_tok[idx]
        x0_norm = self.rms1(x0)
        q = apply_rope(x0_norm @ self.Wq)
        k = apply_rope(x0_norm @ self.Wk)
        v = x0_norm @ self.Wv

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_model)
        mask = torch.triu(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, -1e9)
        attn = F.softmax(scores, dim=-1)
        x1 = x0 + (attn @ v)

        x1_norm = self.rms2(x1)
        h = F.relu(self.W1(x1_norm))
        x2 = x1 + self.W2(h)
        return x2 @ self.W_head + self.b_head


def pack_bittensor(W_np: np.ndarray):
    rows, cols = W_np.shape
    flat = W_np.astype(np.float32).reshape(-1)
    gamma = float(np.mean(np.abs(flat))) if flat.size > 0 else 1.0
    if gamma < 1e-8:
        gamma = 1.0
    scaled = flat / gamma
    trits = np.zeros_like(flat, dtype=np.int8)
    trits[scaled >= 0.5] = 1
    trits[scaled <= -0.5] = -1

    packed = np.zeros((flat.size + 3) // 4, dtype=np.uint8)
    for idx, t in enumerate(trits):
        code = 0b01 if t == 1 else (0b10 if t == -1 else 0b00)
        packed[idx >> 2] |= (code << ((idx & 3) << 1))
    return rows, cols, gamma, packed


def write_tensor(f, arr: np.ndarray):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    f.write(struct.pack("<ii", arr.shape[0], arr.shape[1]))
    f.write(arr.tobytes())


def export_nnn(path: str, tok: ByteBPETokenizer, model: NeurvanaSLM):
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    with open(path, "wb") as f:
        f.write(b"NNN1\x00\x00\x00\x00")
        f.write(struct.pack(
            "<IIIII",
            1,
            len(tok.vocab),
            model.d_model,
            model.W1.weight.shape[1],
            len(tok.merges),
        ))
        for left, right, new_id in tok.merges:
            f.write(struct.pack("<III", left, right, new_id))

        write_tensor(f, sd["W_tok"])
        write_tensor(f, sd["W_head"])
        write_tensor(f, sd["b_head"])
        write_tensor(f, sd["rms1.gamma"])
        write_tensor(f, sd["rms2.gamma"])
        write_tensor(f, sd["Wq"])
        write_tensor(f, sd["Wk"])
        write_tensor(f, sd["Wv"])

        for key in ("W1.weight", "W2.weight"):
            r, c, scale, packed = pack_bittensor(sd[key])
            f.write(struct.pack("<iifI", r, c, scale, len(packed)))
            f.write(packed.tobytes())


@torch.no_grad()
def evaluate_val(model: NeurvanaSLM, val_ids: torch.Tensor, seq_len: int, vocab_size: int, device: str):
    if len(val_ids) < 2:
        return None
    model.eval()
    v_len = min(seq_len, len(val_ids) - 1)
    losses = []
    for start in range(0, len(val_ids) - v_len, v_len):
        x = val_ids[start : start + v_len].unsqueeze(0).to(device)
        y = val_ids[start + 1 : start + v_len + 1].unsqueeze(0).to(device)
        logits = model(x)
        losses.append(F.cross_entropy(logits.view(-1, vocab_size), y.view(-1)).item())
    model.train()
    return sum(losses) / len(losses) if losses else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Path to training .txt corpus")
    p.add_argument("--out", default="build/model.nnn", help="Output .nnn checkpoint path")
    p.add_argument("--merges", type=int, default=256)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--val-split", type=float, default=0.1, help="Fraction of raw text held out for validation")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)

    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()

    # Split raw text BEFORE training BPE merges to prevent validation leakage
    if 0.0 < args.val_split < 1.0 and len(text) >= 20:
        split_idx = max(4, int(len(text) * (1.0 - args.val_split)))
        train_text = text[:split_idx]
        val_text = text[split_idx:]
    else:
        train_text = text
        val_text = ""

    tok = ByteBPETokenizer()
    tok.train(train_text, args.merges)

    train_ids = torch.tensor(tok.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tok.encode(val_text), dtype=torch.long) if val_text else torch.empty(0, dtype=torch.long)
    assert len(train_ids) >= 4, "Training split is too short to train!"

    seq_len = min(args.seq_len, len(train_ids) - 2)
    print(
        f"Seed={args.seed} | train_tokens={len(train_ids)} | val_tokens={len(val_ids)} "
        f"| vocab={len(tok.vocab)} | seq_len={seq_len}"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = NeurvanaSLM(len(tok.vocab), args.d_model, args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for step in range(1, args.steps + 1):
        starts = torch.randint(0, len(train_ids) - seq_len - 1, (args.batch_size,))
        x = torch.stack([train_ids[s : s + seq_len] for s in starts]).to(device)
        y = torch.stack([train_ids[s + 1 : s + seq_len + 1] for s in starts]).to(device)

        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, len(tok.vocab)), y.view(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            model.W1.weight.clamp_(-1.0, 1.0)
            model.W2.weight.clamp_(-1.0, 1.0)

        if step == 1 or step % 100 == 0:
            val_loss = evaluate_val(model, val_ids, seq_len, len(tok.vocab), device)
            val_str = f" | Val Loss: {val_loss:.4f}" if val_loss is not None else ""
            print(f"Step {step}/{args.steps} | Train Loss: {loss.item():.4f}{val_str}")

    export_nnn(args.out, tok, model)
    print(f"Exported 2-bit checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
