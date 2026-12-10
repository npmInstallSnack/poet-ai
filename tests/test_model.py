"""Run from the repo root with:  python -m pytest tests   (or  PYTHONPATH=. python tests/test_model.py)"""
import torch

from ovid.model import GPT, GPTConfig


def _model():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=300, block_size=64, n_layer=3, n_head=4, n_embd=64, dropout=0.0)
    return GPT(cfg).eval()


def _full_logits(m, x):
    cos, sin = m._tables(x.device)
    h = m.wte(x)
    for b in m.blocks:
        h, _ = b(h, cos[: x.size(1)], sin[: x.size(1)])
    return m.head(m.norm(h))


def test_kv_cache_matches_full_forward():
    m = _model()
    x = torch.randint(0, 300, (1, 40))
    with torch.no_grad():
        full = _full_logits(m, x)
        lg, _, past = m(x[:, :20])
        outs = [lg[0, -1]]
        for t in range(20, 40):
            lg, _, past = m(x[:, t:t + 1], past=past)
            outs.append(lg[0, -1])
    assert (full[0, 19:] - torch.stack(outs)).abs().max() < 1e-4


def test_model_is_causal():
    m = _model()
    x = torch.randint(0, 300, (1, 40))
    x2 = x.clone()
    x2[0, 30] = (x2[0, 30] + 1) % 300
    with torch.no_grad():
        a, b = _full_logits(m, x), _full_logits(m, x2)
    assert torch.allclose(a[0, :30], b[0, :30], atol=1e-6)


def test_loss_ignores_masked_targets():
    m = _model().train()
    x = torch.randint(0, 300, (2, 16))
    y = torch.randint(0, 300, (2, 16))
    y[:, :8] = -100
    _, loss, _ = m(x, y)
    assert torch.isfinite(loss)


if __name__ == "__main__":
    test_kv_cache_matches_full_forward(); test_model_is_causal(); test_loss_ignores_masked_targets()
    print("all good")
