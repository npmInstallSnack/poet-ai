"""Qwen path, tested with a tiny random Qwen2 built on the fly (no download, CPU, a few seconds)."""
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("transformers")
pytest.importorskip("peft")

CHATML = ("{% for m in messages %}{{'<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>' + '\\n'}}{% endfor %}"
          "{% if add_generation_prompt %}{{'<|im_start|>assistant\\n'}}{% endif %}")
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    d = tmp_path_factory.mktemp("tinyqwen")
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    text = ["Were you exiled? Yes, I was. I begged Augustus for mercy. Why? Because of a poem and a mistake."] * 50
    tk.train_from_iterator(text, trainers.BpeTrainer(vocab_size=300, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>", chat_template=CHATML)
    fast.save_pretrained(d)
    cfg = Qwen2Config(vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=512, eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id)
    Qwen2ForCausalLM(cfg).save_pretrained(d)
    return d


def test_encode_masks_only_ovids_answers(tiny):
    from transformers import AutoTokenizer
    from ovid import qwen_data as D
    tok = AutoTokenizer.from_pretrained(tiny)
    ids, mask = D.encode(tok, [("Were you exiled?", "Yes, I was."), ("Why?", "A poem and a mistake.", "note text")], 4000)
    shown = tok.decode([i for i, m in zip(ids, mask) if m])
    assert "Yes, I was." in shown and "A poem and a mistake." in shown and "<|im_end|>" in shown
    assert "Were you exiled" not in shown and "note text" not in shown and "system" not in shown
    assert D.encode(tok, [("Were you exiled?", "Yes " * 500)], 1000) is None                      # too long -> skipped
    p = D.render(tok, D.messages_for([("Hi", None, "N")], final_answer=False), True)
    assert p.endswith("<|im_start|>assistant\n") and "[Library note]\nN" in p


def test_lora_training_saves_and_chat_loads(tiny, tmp_path, monkeypatch, capsys):
    from ovid import qwen as Q, qwen_data as D, qwen_train as QT
    monkeypatch.setattr(Q, "CKPT", tmp_path); monkeypatch.setattr(QT, "CKPT", tmp_path)
    data = {"persona": [{"turns": [["Were you exiled?", "Yes, I was. I begged Augustus."]], "group": f"p{i}"} for i in range(30)],
            "threads": [{"turns": [["Were you exiled?", "Yes."], ["Why?", "A poem and a mistake."]], "group": f"t{i}"} for i in range(20)]}
    cache = tmp_path / "cache.json"; cache.write_text(json.dumps({"key": D.cache_key(1, False, 0.1), "data": data}))
    monkeypatch.setattr(D, "CACHE", cache)
    QT.main(["--base", str(tiny), "--name", "t-ovid", "--steps", "6", "--batch-size", "2", "--grad-accum", "2", "--max-len", "1800",
             "--rank", "4", "--eval-every", "3", "--log-every", "2", "--device", "cpu", "--seed", "1", "--no-library"])
    out = capsys.readouterr().out
    assert re.search(r"=== stage: sft\s+preset: qwen\s+device: cpu\s+precision: fp32", out)           # the app's log parser needs these
    assert re.search(r"step\s+\d+/6 \| loss [\d.]+ \| lr [\d.e+-]+ \| [\d.]+s/step \| [\d.]+k tok/s.*?\| [\d.]+ min", out)
    assert re.search(r">> val mix [\d.]+", out) and re.search(r"final val mix [\d.]+", out)
    d = tmp_path / "t-ovid"
    assert (d / "adapter_config.json").exists() and (d / Q.META).exists() and not (tmp_path / "t-ovid.training").exists()
    meta = Q.read_meta(d); assert meta["steps"] in (3, 6) and meta["base"] == str(tiny)       # the best version is kept, not the last
    # chat with it
    m = Q.QwenChat("t-ovid", __import__("torch").device("cpu"))
    got = []
    s = {"temperature": 0.7, "top_k": 20, "top_p": 0.9, "repetition": 1.1, "max_len": 12, "memory": 4}
    text = m.generate([("Hi", "Salve.", None)], "Were you exiled?", "Born at Sulmo\nI was born at Sulmo.", s, on_text=got.append)
    assert isinstance(text, str) and got
    cancel = m.generate([], "Hello", None, {**s, "max_len": 50}, cancelled=lambda: True)               # stop button
    assert len(cancel) <= len(text) + 80
    # deep think uses the same Qwen WITHOUT the Ovid adapter, loaded once; complete() can start the reply for the model
    plain = m.plain(); assert plain is not m and plain.adapter is None and m.plain() is plain and plain.plain() is plain
    shown = []
    out = plain.complete("You are helpful.", [("Hi", None)], s, shown.append, max_new=6, temp=0.0, prefix="**")
    assert out.startswith("**") and shown and all(x.startswith("**") for x in shown)
    from ovid import deepthink
    g = {"text": ""}
    deepthink.run(m, [], "Were you exiled?", None, {**s, "deep_rounds": 2, "deep_tokens": 8}, g)
    assert g["thinking"]["via"] == "plain Qwen" and g["thinking"]["rounds"] and not g["thinking"]["active"]
    # retraining keeps the old one as _prev
    QT.main(["--base", str(tiny), "--name", "t-ovid", "--steps", "2", "--batch-size", "2", "--grad-accum", "1", "--max-len", "1800",
             "--rank", "4", "--eval-every", "2", "--log-every", "1", "--device", "cpu", "--no-library"])
    assert (tmp_path / "t-ovid_prev").exists() and (tmp_path / "t-ovid").exists()


def test_app_lists_loads_and_chats_with_a_qwen(tiny, tmp_path, monkeypatch):
    import time
    from ovid import qwen as Q, qwen_data as D, qwen_train as QT
    from ovid.ui import backend, store
    for mod in (Q, QT, backend):
        monkeypatch.setattr(mod, "CKPT", tmp_path)
    data = {"persona": [{"turns": [["Were you exiled?", "Yes, I was."]], "group": f"p{i}"} for i in range(20)]}
    cache = tmp_path / "cache.json"; cache.write_text(json.dumps({"key": D.cache_key(1, False, 0.1), "data": data}))
    monkeypatch.setattr(D, "CACHE", cache)
    QT.main(["--base", str(tiny), "--name", "ovid-test", "--steps", "2", "--batch-size", "1", "--grad-accum", "1", "--max-len", "1800",
             "--rank", "4", "--eval-every", "2", "--log-every", "1", "--device", "cpu", "--no-library"])
    api = backend.Api(store.Store(tmp_path / "app"))
    time.sleep(0.5)
    ms = [m for m in api.models() if m["stage"] == "qwen"]
    assert [m["file"] for m in ms] == ["ovid-test"] and ms[0]["kind"] == "Qwen fine-tune" and ms[0]["step"] == 2
    r = api.load_model("ovid-test"); assert r.get("ok"), r
    assert api.state()["stage"] == "qwen" and api.state()["loaded"] == "ovid-test"
    api.settings({"max_len": 8, "library": False})
    r = api.send("", "Were you exiled?"); assert r["ok"], r
    for _ in range(400):
        g = api.poll()["gen"]
        if g and g["done"]: break
        time.sleep(0.05)
    assert not g["error"], g
    m = api.chat(r["chat"]["id"])["messages"][-1]
    assert "pending" not in m and m["stats"]["tokens"] >= 0


def test_qwen_build_commands(tmp_path, tiny):
    from ovid.ui import backend, store
    api = backend.Api(store.Store(tmp_path))
    r = api.train_preview({"mode": "qwen_train", "base": str(tiny), "steps": 123, "rank": 8, "name": "my model!", "rank_bad": 1,
                           "steps_ignored": 9, "batch_size": 99999, "dialogue": True, "library": False})
    cmd = r["commands"][0]
    assert "qwen train" in cmd and "--steps 123" in cmd and "--rank 8" in cmd and "--name my-model" in cmd
    assert "--batch-size 64" in cmd and "--dialogue" in cmd and "--no-library" in cmd              # clamped / switches
    assert "error" in api.train_preview({"mode": "qwen_train", "base": "-evil"})
    assert "error" in api.train_preview({"mode": "qwen_train", "base": "Qwen/NotDownloaded-1B"})  # must download first
    assert "qwen download" in api.train_preview({"mode": "qwen_download", "base": "Qwen/Qwen2.5-0.5B-Instruct"})["commands"][0]
    opts = api.train_options()["qwen"]
    assert opts["installed"] and [b["id"] for b in opts["bases"]][1] == "Qwen/Qwen2.5-1.5B-Instruct"


def test_sampler_is_by_answer_and_capped():
    import random
    from ovid import qwen_data as D
    many = [{"turns": [[f"phrasing {i}", "ONE CANNED ANSWER"]], "group": f"g{i}"} for i in range(12)]       # 12 paraphrases, 1 answer
    rare = [{"turns": [["q", f"answer {i}"]], "group": f"r{i}"} for i in range(12)]
    tiny_cat = [{"turns": [["q", "only"]], "group": f"t{i}"} for i in range(3)]                                                 # a 1-answer category
    data = {"persona": many + rare, "threads": rare, "translate": tiny_cat}
    train, val, w = D.make_sampler(data, False, 0.0001, random.Random(0), total_draws=1000, max_repeats=4)
    assert len(train["persona"]) in (12, 13)                # 12 distinct + the single canned one (a group goes to validation), not 24 rows
    assert w["translate"] <= 1 * 4 / 1000 + 1e-9            # a one-answer category can never take a big share
    rng, n = random.Random(1), 0
    for _ in range(1000):
        cat = rng.choices(list(w), weights=list(w.values()))[0]
        if cat == "persona" and D.draw(train, {cat: 1}, rng)[0][1] == "ONE CANNED ANSWER": n += 1
    assert n < 140                                          # ~1/13 of persona draws, not 1/2


def test_grounding_examples_follow_the_library():
    import random
    from ovid import qwen_data as D
    base = {"rag_poem": [type("E", (), {"turns": [("Do you have lines about a storm?", "Here is a passage.", "Metamorphoses 11, lines 1-4 (English translation)\nbody")]})()],
            "persona": [type("E", (), {"turns": [("Where were you born?", "At Sulmo.")]})()]}
    g = D.grounding_examples(base, random.Random(0), n_defer=20, n_cite=5, n_none=5)
    assert all(len(e.turns[0]) == 2 for e in g["defer"])                    # no note given: it must decline, not quote
    c = g["cite"][0].turns[1]; assert c[1] == "That is Metamorphoses 11, lines 1-4, in the English translation." and c[2]
    assert g["cite_none"][0].turns[1][1] in D._NONE_A and len(g["cite_none"][0].turns[1]) == 2


def test_helper_training_and_the_app_using_the_trained_helper(tiny, tmp_path, monkeypatch):
    import time
    from ovid import helper_train as HT, qwen as Q, qwen_train as QT
    from ovid.ui import backend, store
    for mod in (Q, QT, backend):
        monkeypatch.setattr(mod, "CKPT", tmp_path)
    short = "You are the help assistant. Tags: [theme:dark|light]"
    data = {c: [{"turns": [[f"q{i} make it dark", f"[theme:dark] Dark mode is on.", None, short]], "group": f"{c}{i}"} for i in range(12)] for c in HT.WEIGHTS}
    monkeypatch.setattr(HT, "build_examples", lambda seed=1337, scale=1.0, say=print: data)
    QT.main(["--task", "helper", "--base", str(tiny), "--steps", "3", "--batch-size", "1", "--grad-accum", "1", "--max-len", "400",
             "--rank", "4", "--eval-every", "3", "--log-every", "1", "--device", "cpu"])
    d = tmp_path / (Q.slug(str(tiny)) + "-helper")
    meta = Q.read_meta(d)
    assert meta["task"] == "helper" and meta["prompt"] == "compact" and meta["steps"] in (3,)
    api = backend.Api(store.Store(tmp_path / "app"))
    time.sleep(0.4)
    assert [m for m in api.models() if m["stage"] == "qwen"] == []                    # the helper is not offered as a chat model
    info = api.helper_info()
    assert info["engine"] == "trained" and info["has_trained"] and info["model"] == d.name
    api.settings({"helper_trained": False})
    assert api.helper_info()["engine"] == "offline" and api.helper_info()["has_trained"]
    api.settings({"helper_trained": True})
    r = api.helper_send([], "what is the airspeed of a swallow?")                       # not a request the rules know: the trained model answers
    assert r["ok"] and r["engine"] == "trained"
    for _ in range(600):
        j = api.helper_poll()
        if j and j["done"]:
            break
        time.sleep(0.05)
    assert j["done"] and not j["error"] and j["text"]                                    # random weights say nonsense, but it is checked, never a fake claim
    r = api.helper_send([], "make it dark")                                              # the rules still decide a clear request
    for _ in range(100):
        j = api.helper_poll()
        if j and j["done"] and j["gid"] == r["gid"]:
            break
        time.sleep(0.05)
    assert "[theme:dark]" in j["text"]
    p = api.train_preview({"mode": "helper", "steps": 80, "base": str(tiny)})
    assert "helper" in p["commands"][0] and "--steps 80" in p["commands"][0]


def test_training_stops_early_once_validation_stops_improving_and_keeps_the_best(tiny, tmp_path, monkeypatch, capsys):
    from ovid import qwen as Q, qwen_data as D, qwen_train as QT
    monkeypatch.setattr(Q, "CKPT", tmp_path); monkeypatch.setattr(QT, "CKPT", tmp_path)
    data = {"persona": [{"turns": [["Were you exiled?", "Yes, I was. I begged Augustus."]], "group": f"p{i}"} for i in range(30)]}
    cache = tmp_path / "cache.json"; cache.write_text(json.dumps({"key": D.cache_key(1, False, 0.1), "data": data}))
    monkeypatch.setattr(D, "CACHE", cache)
    # min-delta is impossibly large: the first check sets the baseline, the next two count as 'no improvement', so it stops at step 6, not 40
    QT.main(["--base", str(tiny), "--name", "t-early", "--steps", "40", "--batch-size", "2", "--grad-accum", "1", "--max-len", "1800",
             "--rank", "4", "--eval-every", "2", "--patience", "2", "--min-delta", "100", "--log-every", "2", "--device", "cpu", "--no-library"])
    out = capsys.readouterr().out
    assert "stopping early at step 6" in out and "step     40/40" not in out
    meta = Q.read_meta(tmp_path / "t-early")
    assert meta["steps"] == 6 and (tmp_path / "t-early" / "adapter_config.json").exists()


def test_answer_only_loss_equals_the_full_logits_loss_and_trains_lora(tiny):
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from ovid import qwen as Q, qwen_train as QT
    torch.manual_seed(0)
    base = Q.load_base(str(tiny), torch.float32)
    ids = torch.randint(5, 250, (3, 14)); att = torch.ones_like(ids); att[2, 9:] = 0          # one padded row
    lab = ids.clone(); lab[:, :6] = -100; lab[2, 9:] = -100                                  # only the "answer" is trained

    def naive(m):
        lg = m(input_ids=ids, attention_mask=att).logits[:, :-1]; t = lab[:, 1:]; k = t != -100
        return F.cross_entropy(lg[k].float(), t[k], reduction="sum"), int(k.sum())
    want, n = naive(base)
    got, m = QT.answer_loss(base, ids, att, lab)
    assert m == n and torch.allclose(got, want, rtol=1e-4, atol=1e-4)
    peft = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    for p in peft.parameters():                                                                # make LoRA B non-zero so it matters
        if p.requires_grad:
            torch.nn.init.normal_(p, std=0.05)
    want2, _ = naive(peft)
    got2, _ = QT.answer_loss(peft, ids, att, lab)
    assert torch.allclose(got2, want2, rtol=1e-4, atol=1e-4) and not torch.allclose(got2, want, atol=1e-3)
    got2.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in peft.parameters() if p.requires_grad)
    assert QT.gb_in_use(torch.device("cpu")) == ""


def test_mlx_adapter_is_a_real_peft_adapter_with_identical_outputs(tiny, tmp_path):
    pytest.importorskip("mlx.core"); pytest.importorskip("mlx_lm")
    import numpy as np, torch
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from peft import PeftModel
    from ovid import qwen as Q, qwen_train_mlx as M
    rank, alpha = 4, 8.0
    m, _ = load(str(tiny)); m.freeze()
    keys = M.lora_keys("all")
    linear_to_lora_layers(m, len(m.layers), {"rank": rank, "scale": alpha / rank, "dropout": 0.0, "keys": keys})
    mx.random.seed(3)
    for name, v in tree_flatten(m.trainable_parameters()):                                   # LoRA B starts at zero: make it matter
        pass
    m.update({"model": {"layers": [{"self_attn": {p: {"lora_a": mx.random.normal(l.self_attn.q_proj.lora_a.shape if p == "q_proj" else getattr(l.self_attn, p).lora_a.shape) * 0.1,
                                                      "lora_b": mx.random.normal(getattr(l.self_attn, p).lora_b.shape) * 0.1}
                                                  for p in ("q_proj", "k_proj", "v_proj", "o_proj")},
                                    "mlp": {p: {"lora_a": mx.random.normal(getattr(l.mlp, p).lora_a.shape) * 0.1, "lora_b": mx.random.normal(getattr(l.mlp, p).lora_b.shape) * 0.1}
                                            for p in ("gate_proj", "up_proj", "down_proj")}} for l in m.layers]}})
    mx.eval(m.parameters())
    out = tmp_path / "adapter"
    M.save_adapter(out, m, rank, alpha, 0.0, keys, str(tiny))
    ids = np.array([[5, 9, 20, 33, 41, 7, 8]], dtype=np.int32)
    want = np.array(m(mx.array(ids)).astype(mx.float32))                                     # MLX: base + LoRA
    base = Q.load_base(str(tiny), torch.float32)
    peft = PeftModel.from_pretrained(base, str(out)).eval()
    with torch.no_grad():
        got = peft(input_ids=torch.tensor(ids.astype(np.int64))).logits.numpy()
        plain = Q.load_base(str(tiny), torch.float32).eval()(input_ids=torch.tensor(ids.astype(np.int64))).logits.numpy()
    effect, err = float(np.abs(got - plain).max()), float(np.abs(got - want).max())
    assert effect > 0.05                                                                     # the adapter really changes the output ...
    assert err < 0.02 * effect, (err, effect)                                                # ... and PEFT reproduces MLX to within CPU rounding (a wrong transpose or scale would miss by ~the whole effect)
    # round trip of the key/transposition mapping
    flat = dict(tree_flatten(m.trainable_parameters()))
    back = M.from_peft(M.to_peft(flat))
    assert set(back) == set(flat) and all(np.array_equal(np.array(back[k]), np.array(flat[k])) for k in flat)


def test_mlx_engine_trains_end_to_end_and_the_app_can_load_the_result(tiny, tmp_path, monkeypatch, capsys):
    pytest.importorskip("mlx.core"); pytest.importorskip("mlx_lm")
    from ovid import qwen as Q, qwen_data as D, qwen_train as QT
    from ovid.ui import jobs
    monkeypatch.setattr(Q, "CKPT", tmp_path); monkeypatch.setattr(QT, "CKPT", tmp_path)
    data = {"persona": [{"turns": [["Were you exiled?", "Yes, I was. I begged Augustus."]], "group": f"p{i}"} for i in range(30)],
            "threads": [{"turns": [["Were you exiled?", "Yes."], ["Why?", "A poem and a mistake."]], "group": f"t{i}"} for i in range(20)]}
    cache = tmp_path / "cache.json"; cache.write_text(json.dumps({"key": D.cache_key(1, False, 0.1), "data": data}))
    monkeypatch.setattr(D, "CACHE", cache)
    QT.main(["--engine", "mlx", "--base", str(tiny), "--name", "t-mlx", "--steps", "40", "--batch-size", "2", "--grad-accum", "2", "--max-len", "1800", "--grad-checkpoint",
             "--rank", "4", "--eval-every", "2", "--patience", "2", "--min-delta", "100", "--log-every", "2", "--seed", "1", "--no-library"])
    out = capsys.readouterr().out
    steps = [jobs.STEP.search(l) for l in out.splitlines() if l.startswith("step")]
    assert steps and all(steps)                                                              # the app's Train tab can read the log
    assert re.search(r"=== stage: sft\s+preset: qwen\s+device: mlx\s+precision: bf16", out) and "by kind:" in out
    assert "stopping early" in out and "step     40/40" not in out
    d = tmp_path / "t-mlx"
    assert (d / "adapter_model.safetensors").exists() and (d / "adapter_config.json").exists()
    meta = Q.read_meta(d); assert meta["engine"] == "mlx" and meta["base"] == str(tiny) and meta["steps"] >= 1
    m = Q.QwenChat("t-mlx", __import__("torch").device("cpu"))                               # the PyTorch chat loads the MLX-trained adapter
    s = {"temperature": 0.7, "top_k": 20, "top_p": 0.9, "repetition": 1.1, "max_len": 8, "memory": 4}
    assert isinstance(m.generate([], "Were you exiled?", None, s), str)
