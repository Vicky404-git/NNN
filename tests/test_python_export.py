#!/usr/bin/env python3
"""Integration test: verifies Python -> .nnn -> C++ logit parity and checkpoint validation."""
import importlib.util
import pathlib
import subprocess
import tempfile
import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "neurvana"

spec = importlib.util.spec_from_file_location("train_export", ROOT / "scripts" / "train_export.py")
te = importlib.util.module_from_spec(spec)
spec.loader.exec_module(te)


def main():
    assert BIN.exists(), f"Missing binary {BIN}; run `make` first."

    te.set_seed(123)
    corpus = "Thy soul know'st not the depth of my yearning.\n" * 6
    tok = te.ByteBPETokenizer()
    tok.train(corpus, num_merges=16)

    vocab_size = len(tok.vocab)
    d_model = 16
    hidden_dim = 32
    model = te.NeurvanaSLM(vocab_size, d_model, hidden_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    train_ids = torch.tensor(tok.encode(corpus), dtype=torch.long)
    for _ in range(15):
        x = train_ids[:-1].unsqueeze(0)
        y = train_ids[1:].unsqueeze(0)
        loss = F.cross_entropy(model(x).view(-1, vocab_size), y.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            model.W1.weight.clamp_(-1.0, 1.0)
            model.W2.weight.clamp_(-1.0, 1.0)

    test_prompt = "Thy soul know'st not"
    prompt_ids = tok.encode(test_prompt)

    model.eval()
    with torch.no_grad():
        py_logits = model(torch.tensor([prompt_ids], dtype=torch.long))[0].cpu().numpy()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        ckpt_path = tmp / "parity.nnn"
        logits_path = tmp / "cpp_logits.bin"
        te.export_nnn(str(ckpt_path), tok, model)

        # 1. Parity via exact token IDs
        ids_csv = ",".join(str(i) for i in prompt_ids)
        subprocess.run(
            [str(BIN), "--load", str(ckpt_path), "--token-ids", ids_csv, "--dump-logits", str(logits_path)],
            check=True,
        )
        cpp_logits = np.fromfile(logits_path, dtype=np.float32).reshape(py_logits.shape)

        max_diff = float(np.max(np.abs(py_logits - cpp_logits)))
        mean_diff = float(np.mean(np.abs(py_logits - cpp_logits)))
        assert max_diff < 1e-4, f"Python/C++ logit mismatch! max_diff={max_diff:.6f}"

        # 2. Tokenizer + prompt parity via --prompt
        logits_prompt_path = tmp / "cpp_logits_prompt.bin"
        subprocess.run(
            [str(BIN), "--load", str(ckpt_path), "--prompt", test_prompt, "--dump-logits", str(logits_prompt_path)],
            check=True,
        )
        cpp_prompt_logits = np.fromfile(logits_prompt_path, dtype=np.float32).reshape(py_logits.shape)
        prompt_diff = float(np.max(np.abs(py_logits - cpp_prompt_logits)))
        assert prompt_diff < 1e-4, f"Tokenizer/prompt mismatch! max_diff={prompt_diff:.6f}"

        # 3. Corrupted/truncated checkpoint rejection test
        bad_ckpt = tmp / "truncated.nnn"
        bad_ckpt.write_bytes(ckpt_path.read_bytes()[:-17])
        res = subprocess.run(
            [str(BIN), "--load", str(bad_ckpt), "--token-ids", ids_csv, "--dump-logits", str(logits_path)],
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, "Expected truncated .nnn file to fail loading!"

    print(
        f"[PASS] Python <-> C++ checkpoint parity verified "
        f"(shape={py_logits.shape}, max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e})"
    )


if __name__ == "__main__":
    main()
