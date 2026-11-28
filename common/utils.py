"""
Ortak yardımcılar — Yiğit (Y2.1).

* `set_seed`      : Python / NumPy / PyTorch seed'leri (isteğe bağlı cuDNN determinizmi)
* `git_commit`    : sonuçların hangi kod sürümüyle üretildiğini kaydetmek için kısa commit hash
* `save_history`  : plan Bölüm 2.2 CSV şemasında kayıt (fazla sütunlara izin verir)
* `Checkpointer`  : uzun Kaggle koşularında /kaggle/working'e periyodik checkpoint + kaldığı
                    yerden devam (model, optimizer, RNG durumları ve o ana kadarki geçmiş)
* `kaggle_paths`  : Kaggle'da mı lokalde mi çalışıldığına göre çıktı klasörleri

Not: `common/mnist_exp.py` ve `common/synthetic.py` kendi geçici yardımcılarıyla sonuç üretti.
Sonuçlar değişmesin diye o modüller bu dosyaya taşınmadı; yeni kod (E6) bunu kullanır.
"""
from __future__ import annotations

import os
import random
import subprocess
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd
import torch

CSV_COLS = ["exp", "optimizer", "seed", "lr", "beta1", "beta2", "step",
            "train_loss", "test_loss", "test_acc"]


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Python, NumPy ve PyTorch seed'lerini ayarlar.

    deterministic=True cuDNN'i deterministik moda alır (daha yavaş). Varsayılan False:
    aynı seed aynı başlangıç ağırlıklarını ve aynı minibatch dizisini verir, ama GPU'daki
    konvolüsyonlar bit düzeyinde tekrarlanabilir olmayabilir (cudnn.benchmark açık).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def git_commit(root: str) -> str:
    """Repo'nun kısa commit hash'i; git yoksa boş string."""
    try:
        out = subprocess.run(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except Exception:
        return ""


def save_history(rows: Iterable[dict], path: str, extra_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """Kayıt satırlarını Bölüm 2.2 sütun sırasıyla CSV'ye yazar (eksik sütunlar NaN)."""
    df = pd.DataFrame(list(rows))
    cols = CSV_COLS + [c for c in (extra_cols or []) if c not in CSV_COLS]
    cols += [c for c in df.columns if c not in cols]
    df = df.reindex(columns=cols)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df.to_csv(path, index=False)
    return df


def kaggle_paths(root: str):
    """(results_root, figures_dir, ckpt_dir).

    Kaggle'da çıktılar klonlanan repo'nun içine yazılır (/kaggle/working/DeepLearning_Proje/...),
    böylece Output sekmesinde repo ile aynı klasör yapısıyla görünür; checkpoint'ler
    /kaggle/working/ckpt altında tutulur (repo'ya girmez).
    """
    results_root = os.path.join(root, "results")
    figures_dir = os.path.join(root, "figures")
    if os.path.exists("/kaggle/working"):
        ckpt_dir = "/kaggle/working/ckpt"
    else:
        ckpt_dir = os.path.join(root, ".ckpt")
    return results_root, figures_dir, ckpt_dir


class Checkpointer:
    """Periyodik checkpoint ve kaldığı yerden devam.

    Kaydedilen: model + optimizer state_dict, CPU/CUDA RNG durumları, minibatch generator
    durumu, adım sayısı ve o ana kadarki geçmiş satırları. Kaggle oturumu koparsa aynı
    hücreyi yeniden çalıştırmak koşuyu kaldığı adımdan sürdürür.
    """

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def exists(self) -> bool:
        return os.path.isfile(self.path)

    def save(self, *, step: int, model, optimizer, rows: list, batch_gen: Optional[torch.Generator] = None,
             extra: Optional[dict] = None) -> None:
        state = {
            "step": int(step),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rows": list(rows),
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "batch_gen": batch_gen.get_state() if batch_gen is not None else None,
            "extra": extra or {},
        }
        tmp = self.path + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.path)          # yazma yarıda kesilirse eski checkpoint bozulmaz

    def load(self, *, model, optimizer, batch_gen: Optional[torch.Generator] = None, map_location=None) -> dict:
        state = torch.load(self.path, map_location=map_location, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng_cpu"])
        if state.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["rng_cuda"])
        if batch_gen is not None and state.get("batch_gen") is not None:
            batch_gen.set_state(state["batch_gen"])
        return state
