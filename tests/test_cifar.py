"""Unit tests for common/cifar_exp.py (CPU, sahte veriyle).  Run with:  pytest -q tests/"""

import os
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common.cifar_exp as ce  # noqa: E402
from common.cifar_exp import CIFARNet, count_params, run_cifar, summarize  # noqa: E402


def _fake_cifar(n=512, seed=0):
    """Sınıfa bağlı bir desen içeren öğrenilebilir sahte veri (N, 3, 32, 32)."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    patterns = torch.randn(10, 3, 32, 32, generator=g)
    X = 0.8 * patterns[y] + torch.randn(n, 3, 32, 32, generator=g)
    return X, y


def test_architecture_shape_and_params():
    m = CIFARNet()
    out = m(torch.randn(4, 3, 32, 32))
    assert out.shape == (4, 10)
    # conv1 6,976 + conv2 147,520 + fc1 1,573,248 + fc2 73,920 + fc3 1,930
    assert count_params(m) == 1_803_594


def test_lrn_matches_tensorflow_formula():
    """TF: b = a / (bias + alpha * sum_{|j-c|<=r} a_j^2)^beta, r=4, bias=1, alpha=0.001/9, beta=0.75."""
    torch.manual_seed(0)
    x = torch.randn(2, 64, 5, 5, dtype=torch.float64)
    r, bias, alpha, beta = 4, 1.0, 0.001 / 9.0, 0.75
    sq = x * x
    C = x.shape[1]
    sums = torch.stack([sq[:, max(0, c - r):min(C, c + r + 1)].sum(1) for c in range(C)], 1)
    tf_out = x / (bias + alpha * sums) ** beta
    pt_out = CIFARNet().lrn.double()(x)
    assert torch.allclose(tf_out, pt_out, atol=1e-12)


def _short_run(tmp_path=None, **kw):
    X, y = _fake_cifar(n=640)
    X, y, Xt, yt = X[:512], y[:512], X[512:], y[512:]     # aynı desenler, ayrık örnekler
    args = dict(optimizer_name="amsgrad", lr=1e-3, iters=60, batch_size=32, seed=0,
                eval_every=10, train_eval_size=256, verbose=False)
    args.update(kw)
    return run_cifar(X, y, Xt, yt, **args)


def test_short_run_learns_and_writes_csv(tmp_path):
    csv = tmp_path / "amsgrad_seed0.csv"
    res = _short_run(csv_path=str(csv), iters=120)
    df = pd.read_csv(csv)
    assert list(df.columns[:10]) == ["exp", "optimizer", "seed", "lr", "beta1", "beta2", "step",
                                     "train_loss", "test_loss", "test_acc"]
    assert df.step.iloc[0] == 0 and df.step.iloc[-1] == 120
    assert df.train_loss.iloc[-1] < df.train_loss.iloc[0]
    assert res["final_test_acc"] > 0.2          # rastgele tahmin 0.1


def test_same_seed_is_deterministic():
    a = _short_run()["history"]
    b = _short_run()["history"]
    pd.testing.assert_frame_equal(a.drop(columns="seconds"), b.drop(columns="seconds"))


def test_checkpoint_resume_matches_uninterrupted(tmp_path, monkeypatch):
    ref = _short_run()["history"]

    ckpt = str(tmp_path / "ck.pt")
    real = ce.sample_batch
    calls = {"n": 0}

    def crashing(*a, **k):
        calls["n"] += 1
        if calls["n"] == 35:                     # adım 35'te "oturum koptu"
            raise RuntimeError("simulated crash")
        return real(*a, **k)

    monkeypatch.setattr(ce, "sample_batch", crashing)
    with pytest.raises(RuntimeError):
        _short_run(ckpt_path=ckpt, ckpt_every=20)
    assert os.path.isfile(ckpt)                  # adım 20'de checkpoint alınmış olmalı

    monkeypatch.setattr(ce, "sample_batch", real)
    resumed = _short_run(ckpt_path=ckpt, ckpt_every=20)["history"]
    assert not os.path.isfile(ckpt)              # bitince silinir
    cols = ["step", "train_loss", "test_loss", "test_acc", "train_mb_loss"]
    pd.testing.assert_frame_equal(ref[cols].reset_index(drop=True), resumed[cols].reset_index(drop=True))


def test_summarize_mean_std():
    rows = []
    for opt in ("adam", "amsgrad"):
        for s, v in enumerate((1.0, 2.0, 3.0)):
            rows.append(dict(optimizer=opt, seed=s, lr=1e-3, beta2=0.999, step=100,
                             train_loss=v, test_loss=v, test_acc=v / 10))
    out = summarize(pd.DataFrame(rows)).set_index("optimizer")
    assert out.loc["adam", "train_loss_mean"] == 2.0
    assert abs(out.loc["adam", "train_loss_std"] - 1.0) < 1e-12
    assert out.loc["amsgrad", "n_seeds"] == 3
