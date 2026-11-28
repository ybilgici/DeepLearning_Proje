"""
E6 — CIFAR-10 CIFARNET deneyi — Yiğit (Y2.3, Y3.1, Y3.3, Y4.1).

Makale (Bölüm 5.2): iki konvolüsyon katmanı (64 kanal, 6×6 çekirdek), ardından 384 ve 192
birimlik iki tam bağlantılı katman; konvolüsyonlar arasında 2×2 max pooling ve local response
normalization (LRN); tam bağlantılı katmanlar arasında keep-prob 0.5 dropout; batch 128.

Makalede olmayan, bizim belirlediğimiz detaylar (README "Sapmalar" tablosunda da var):
* Katman sırası TensorFlow CIFAR-10 tutorial'ındaki gibi:
      conv1 → ReLU → maxpool 2×2 → LRN → conv2 → ReLU → LRN → maxpool 2×2 → fc384 → ReLU
      → dropout(0.5) → fc192 → ReLU → fc10
  TF'deki "SAME" dolgu (6×6 çekirdek için üst/sol 2, alt/sağ 3 piksel) ile
  32×32 → 16×16 → 8×8; toplam 1.80M parametre.
* LRN parametreleri TF tutorial'dan: depth_radius=4, bias=1, alpha=0.001/9, beta=0.75.
  PyTorch karşılığı LocalResponseNorm(size=9, alpha=0.001, beta=0.75, k=1)
  (PyTorch alpha'yı size'a böler, TF bölmez: 0.001/9 · 9 = 0.001). tests/test_cifar.py doğrular.
* Veri artırma (augmentation) yok; kanal bazında standart normalizasyon.
* PyTorch varsayılan ağırlık başlatması.
* Optimizer ayarları E4/E5 ile aynı: eps=1e-8, bias_correction=True, sabit α.
* İterasyon bütçesi makaledeki ~2M yerine Kaggle'a sığacak şekilde küçültüldü
  (notebook'taki hız ölçümüne göre seçilir ve best_cfgs.json'a yazılır).

Adil karşılaştırma: aynı seed'de Adam ve AMSGrad aynı başlangıç ağırlıklarını, aynı minibatch
dizisini ve aynı dropout rastgele sayı akışını görür.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.data import make_generator, sample_batch
from common.mnist_exp import make_optimizer
from common.utils import Checkpointer, save_history, set_seed

EXTRA_COLS = ["train_acc", "train_mb_loss", "seconds"]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class CIFARNet(nn.Module):
    def __init__(self, num_classes: int = 10, dropout: float = 0.5):
        super().__init__()
        # 6×6 çift boyutlu çekirdekte "same" dolgu asimetrik: TF'deki gibi üst/sol 2, alt/sağ 3
        self.pad = nn.ZeroPad2d((2, 3, 2, 3))
        self.conv1 = nn.Conv2d(3, 64, kernel_size=6)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=6)
        self.pool = nn.MaxPool2d(2)
        self.lrn = nn.LocalResponseNorm(size=9, alpha=0.001, beta=0.75, k=1.0)
        self.fc1 = nn.Linear(64 * 8 * 8, 384)
        self.fc2 = nn.Linear(384, 192)
        self.fc3 = nn.Linear(192, num_classes)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.lrn(self.pool(F.relu(self.conv1(self.pad(x)))))
        x = self.pool(self.lrn(F.relu(self.conv2(self.pad(x)))))
        x = torch.flatten(x, 1)
        x = self.drop(F.relu(self.fc1(x)))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def build_cifarnet(device) -> nn.Module:
    return CIFARNet().to(device)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Değerlendirme
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor, chunk: int = 2500):
    """Ortalama cross-entropy ve doğruluk (eval modu: dropout kapalı)."""
    was_training = model.training
    model.eval()
    loss_sum, correct = 0.0, 0
    for s in range(0, X.shape[0], chunk):
        logits = model(X[s:s + chunk])
        loss_sum += F.cross_entropy(logits, y[s:s + chunk], reduction="sum").item()
        correct += (logits.argmax(1) == y[s:s + chunk]).sum().item()
    if was_training:
        model.train()
    return loss_sum / X.shape[0], correct / X.shape[0]


def fixed_subset(X: torch.Tensor, y: torch.Tensor, n: int, seed: int = 999):
    """Train loss'u her değerlendirmede aynı alt kümede ölçmek için sabit örneklem."""
    if n >= X.shape[0]:
        return X, y
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(X.shape[0], generator=g)[:n].to(X.device)
    return X.index_select(0, idx), y.index_select(0, idx)


# ---------------------------------------------------------------------------
# Hız ölçümü (Y2.3)
# ---------------------------------------------------------------------------
def measure_throughput(X: torch.Tensor, y: torch.Tensor, *, optimizer_name: str = "amsgrad",
                       batch_size: int = 128, steps: int = 300, warmup: int = 50) -> float:
    """Saniyedeki eğitim iterasyonu (optimizer adımı dahil, değerlendirme hariç)."""
    device = X.device
    set_seed(0)
    model = build_cifarnet(device)
    opt = make_optimizer(optimizer_name, model.parameters(), lr=1e-3, eps=1e-8, bias_correction=True)
    gen = make_generator(0, device=device)

    def one():
        xb, yb = sample_batch(X, y, batch_size, generator=gen)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(xb), yb).backward()
        opt.step()

    for _ in range(warmup):
        one()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        one()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return steps / (time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# Tek koşu
# ---------------------------------------------------------------------------
def run_cifar(
    X_train: torch.Tensor, y_train: torch.Tensor, X_test: torch.Tensor, y_test: torch.Tensor, *,
    optimizer_name: str, lr: float, beta1: float = 0.9, beta2: float = 0.999,
    eps: float = 1e-8, bias_correction: bool = True, lr_schedule: str = "const",
    iters: int = 50_000, batch_size: int = 128, seed: int = 0,
    eval_every: int = 1000, train_eval_size: int = 10_000, selection_window: int = 500,
    exp: str = "e6", csv_path: Optional[str] = None,
    ckpt_path: Optional[str] = None, ckpt_every: int = 5000, verbose: bool = True,
) -> Dict[str, object]:
    """Bir (optimizer, α, β₂, seed) koşusu. Her `eval_every` adımda:
    sabit 10k'lık train alt kümesinde ve tüm test kümesinde loss/accuracy (eval modu) ve
    son `eval_every` adımın ortalama minibatch loss'u (train modu, dropout açık) kaydedilir.

    ckpt_path verilirse her `ckpt_every` adımda checkpoint alınır ve CSV ara sonucu yazılır;
    aynı ayarlarla tekrar çağrılınca kaldığı yerden devam eder. Koşu bitince checkpoint silinir.
    """
    device = X_train.device
    opt_name = optimizer_name.lower()
    cfg_sig = dict(optimizer=opt_name, lr=lr, beta1=beta1, beta2=beta2, eps=eps,
                   bias_correction=bias_correction, lr_schedule=lr_schedule, iters=iters,
                   batch_size=batch_size, seed=seed, eval_every=eval_every)

    set_seed(seed)
    model = build_cifarnet(device)
    opt = make_optimizer(opt_name, model.parameters(), lr=lr, beta1=beta1, beta2=beta2, eps=eps,
                         bias_correction=bias_correction, lr_schedule=lr_schedule)
    batch_gen = make_generator(seed + 10_000, device=device)
    Xtr_eval, ytr_eval = fixed_subset(X_train, y_train, train_eval_size)

    rows: List[dict] = []
    start = 0
    elapsed_before = 0.0
    ckpt = Checkpointer(ckpt_path) if ckpt_path else None
    if ckpt is not None and ckpt.exists():
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if st.get("extra", {}).get("cfg") == cfg_sig:
            st = ckpt.load(model=model, optimizer=opt, batch_gen=batch_gen, map_location=device)
            start, rows = st["step"], list(st["rows"])
            elapsed_before = st["extra"].get("elapsed", 0.0)
            if verbose:
                print(f"  ↻ checkpoint'ten devam: adım {start:,}")
        elif verbose:
            print("  (eski checkpoint farklı ayarlara ait, sıfırdan başlanıyor)")

    def record(step, mb_loss_mean, elapsed):
        tr_loss, tr_acc = evaluate(model, Xtr_eval, ytr_eval)
        te_loss, te_acc = evaluate(model, X_test, y_test)
        rows.append(dict(exp=exp, optimizer=opt_name, seed=int(seed), lr=float(lr), beta1=float(beta1),
                         beta2=float(beta2), step=int(step), train_loss=tr_loss, test_loss=te_loss,
                         test_acc=te_acc, train_acc=tr_acc, train_mb_loss=mb_loss_mean,
                         seconds=round(elapsed, 1)))
        return rows[-1]

    model.train()
    t0 = time.perf_counter()
    if start == 0:
        record(0, float("nan"), 0.0)

    mb_sum = torch.zeros((), device=device)          # .item() senkronizasyonunu azaltmak için GPU'da topla
    mb_n = 0
    sel_sum = torch.zeros((), device=device)
    sel_n = 0
    for step in range(start + 1, iters + 1):
        xb, yb = sample_batch(X_train, y_train, batch_size, generator=batch_gen)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        opt.step()
        ld = loss.detach()
        mb_sum += ld
        mb_n += 1
        if step > iters - selection_window:
            sel_sum += ld
            sel_n += 1

        if step % eval_every == 0 or step == iters:
            elapsed = elapsed_before + time.perf_counter() - t0
            r = record(step, (mb_sum / max(mb_n, 1)).item(), elapsed)
            mb_sum.zero_(); mb_n = 0
            if not np.isfinite(r["train_mb_loss"]):
                print(f"  ✗ adım {step}: loss NaN/inf — koşu durduruldu (α çok büyük olabilir)")
                break
            if verbose and (step % (eval_every * 5) == 0 or step == iters):
                print(f"  [{opt_name} s{seed}] adım {step:>7,}/{iters:,} | mb {r['train_mb_loss']:.4f} | "
                      f"train {r['train_loss']:.4f} ({r['train_acc']*100:.1f}%) | "
                      f"test {r['test_loss']:.4f} ({r['test_acc']*100:.1f}%) | {elapsed/60:.1f} dk")

        if ckpt is not None and step % ckpt_every == 0 and step < iters:
            elapsed = elapsed_before + time.perf_counter() - t0
            ckpt.save(step=step, model=model, optimizer=opt, rows=rows, batch_gen=batch_gen,
                      extra={"cfg": cfg_sig, "elapsed": elapsed})
            if csv_path:
                save_history(rows, csv_path, EXTRA_COLS)

    hist = save_history(rows, csv_path, EXTRA_COLS) if csv_path else pd.DataFrame(rows)
    if ckpt is not None and ckpt.exists():
        try:
            os.remove(ckpt_path)
        except OSError:
            pass
    last = rows[-1]
    return {
        "history": hist,
        "last_window_mb_loss": (sel_sum / sel_n).item() if sel_n else float("nan"),
        "final_train_loss": last["train_loss"], "final_test_loss": last["test_loss"],
        "final_test_acc": last["test_acc"], "seconds": elapsed_before + time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Grid search (Y3.1) ve final koşular (Y3.3)
# ---------------------------------------------------------------------------
def run_grid(X_train, y_train, X_test, y_test, *, lrs: Sequence[float], beta2s: Sequence[float],
             optimizers: Sequence[str] = ("adam", "amsgrad"), iters: int = 5000, seed: int = 0,
             selection_window: int = 500, eval_every: int = 1000, verbose: bool = True, **kw):
    """Seed 0'da kısa koşularla grid. Seçim kriteri (E4/E5 ile aynı, önceden belirlendi):
    son `selection_window` iterasyonun ortalama minibatch train loss'u. NaN olan koşu elenir."""
    recs = []
    for opt_name in optimizers:
        for b2 in beta2s:
            for lr in lrs:
                res = run_cifar(X_train, y_train, X_test, y_test, optimizer_name=opt_name, lr=lr,
                                beta2=b2, iters=iters, seed=seed, eval_every=eval_every,
                                selection_window=selection_window, verbose=False, **kw)
                rec = dict(exp="e6_grid", optimizer=opt_name, seed=seed, lr=lr, beta1=0.9, beta2=b2,
                           iters=iters, last_window_mb_loss=res["last_window_mb_loss"],
                           final_train_loss=res["final_train_loss"], final_test_loss=res["final_test_loss"],
                           final_test_acc=res["final_test_acc"], seconds=round(res["seconds"], 1))
                recs.append(rec)
                if verbose:
                    print(f"[{opt_name:7s}] lr={lr:<7g} b2={b2:<5g} | last{selection_window}_mb="
                          f"{rec['last_window_mb_loss']:.4f} | test={rec['final_test_loss']:.4f} "
                          f"({rec['final_test_acc']*100:.1f}%) | {rec['seconds']:.0f}s")
    grid = pd.DataFrame(recs)
    best = {}
    for opt_name in optimizers:
        sub = grid[(grid.optimizer == opt_name) & np.isfinite(grid.last_window_mb_loss)]
        top = sub.sort_values("last_window_mb_loss").iloc[0]
        best[opt_name] = dict(lr=float(top.lr), beta1=0.9, beta2=float(top.beta2),
                              last_window_mb_loss=float(top.last_window_mb_loss))
    return grid, best


def save_best(path: str, best: dict, iters: int, extra: Optional[dict] = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {"iters": int(iters), **best, **(extra or {})}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print("kaydedildi:", path)


def load_best(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def run_finals(X_train, y_train, X_test, y_test, *, best: dict, optimizers: Sequence[str],
               seeds: Sequence[int], iters: int, results_dir: str, ckpt_dir: str, **kw) -> pd.DataFrame:
    """Seçilen config'lerle final koşuları. Her koşu results_dir/<opt>_seed<k>.csv yazar."""
    frames = []
    for opt_name in optimizers:
        c = best[opt_name]
        for seed in seeds:
            print(f"▶ {opt_name} seed={seed} lr={c['lr']:g} b2={c['beta2']:g} iters={iters:,}")
            res = run_cifar(X_train, y_train, X_test, y_test, optimizer_name=opt_name, lr=c["lr"],
                            beta1=c.get("beta1", 0.9), beta2=c["beta2"], iters=iters, seed=seed,
                            csv_path=os.path.join(results_dir, f"{opt_name}_seed{seed}.csv"),
                            ckpt_path=os.path.join(ckpt_dir, f"e6_{opt_name}_seed{seed}.pt"), **kw)
            frames.append(res["history"])
    return pd.concat(frames, ignore_index=True)


def load_results(results_dir: str) -> pd.DataFrame:
    """results_dir/*_seed*.csv dosyalarını (iki hesaptan gelenler dahil) birleştirir."""
    import glob
    files = sorted(glob.glob(os.path.join(results_dir, "*_seed*.csv")))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Her optimizer için son adımda ortalama ± std (seed'ler arası)."""
    rows = []
    for opt_name, g in df.groupby("optimizer"):
        last = g[g.step == g.step.max()]
        n = last.seed.nunique()
        sd = (lambda c: last[c].std(ddof=1)) if n > 1 else (lambda c: 0.0)
        rows.append(dict(optimizer=opt_name, lr=last.lr.iloc[0], beta2=last.beta2.iloc[0],
                         step=int(last.step.iloc[0]), n_seeds=n,
                         train_loss_mean=last.train_loss.mean(), train_loss_std=sd("train_loss"),
                         test_loss_mean=last.test_loss.mean(), test_loss_std=sd("test_loss"),
                         test_acc_mean=last.test_acc.mean(), test_acc_std=sd("test_acc")))
    return pd.DataFrame(rows)
