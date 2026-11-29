# DeepLearning_Proje

CMP4509 Introduction to Deep Learning — Term Project (Fall 2026)

Reproduction of **“On the Convergence of Adam and Beyond”** (Reddi, Kale & Kumar, ICLR 2018, [arXiv:1904.09237](https://arxiv.org/abs/1904.09237)).

**Team:** Yiğit (infrastructure, optimizers, E6 CIFARNET) · Anıl (theory, synthetic experiments E1–E3) · Ahmet (data loaders, MNIST experiments E4–E5)

## What we reproduce

The paper shows that Adam can converge to the *worst* point of a simple convex problem: its exponential moving average of squared gradients forgets rare large gradients, so the effective learning rate can grow (Γ_t can be negative). It proposes **AMSGrad**, which keeps `v̂_t = max(v̂_{t−1}, v_t)` so the learning rate never increases.

| Claim | Experiments | Notebooks |
|---|---|---|
| **A.** Adam fails, AMSGrad converges on the synthetic problem | E1 online (Fig. 1), E2 stochastic (Fig. 1), E3 Theorem 1 example + β₂ × C heatmap (our addition) | `01`, `02`, `03` |
| **B.** AMSGrad ≥ Adam on real data | E4 MNIST logistic regression, E5 MNIST MLP, E6 CIFAR-10 CIFARNET (Fig. 2) | `04`, `05`, `06` |

## Results

| Exp. | Setting | Adam | AMSGrad | Paper | Verdict |
|---|---|---|---|---|---|
| E1 | online, α/√t, 7M steps | x = +1.000, R_T/T = 0.199 (theory for x ≡ +1: 20/101 = 0.198) | x = −0.999, R_T/T = 0.013 | Adam stuck at +1, R_T/T ≈ 0.2; AMSGrad → −1 | ✅ reproduced |
| E2 | stochastic, 10M steps, 5 seeds | x = +0.996 ± 0.004 | x = −0.995 ± 0.003 | same | ✅ reproduced |
| E3 | Theorem 1, C ∈ {3, 5, 10}, 1M steps | x = +1; R_T/T = 0.667 / 2.000 / 5.334 = (2C−4)/3 exactly | x ≈ −1; R_T/T ≈ 0.0007 | Theorem 1 lower bound | ✅ reproduced; induction invariant `x_{3t+1}=1` observed |
| E3 | β₂ × C heatmap (40 × 40) | fails in 41.9 % of cells with β₁ = 0, **0 %** with β₁ = 0.9 | never fails | not in paper | our addition (see notebook 03) |
| E4 | MNIST logistic regression, 5000 it, 5 seeds | train 0.2477 ± 0.0005, test 0.2694 ± 0.0012, acc 92.45 % | train 0.2473 ± 0.0014, test 0.2846 ± 0.0034, acc 92.28 % | AMSGrad slightly better | ≈ tie (difference within / near seed std) |
| E5 | MNIST MLP, 5000 it, 5 seeds | train 0.0200 ± 0.0033, test 0.0841 ± 0.0044, acc 97.69 % | train 0.0135 ± 0.0016, test 0.0840 ± 0.0033, acc 97.73 % | AMSGrad slightly better | train loss lower for AMSGrad; test ≈ tie |
| E6 | CIFAR-10 CIFARNET, 80k it, 3 seeds (α = 3e-4, β₂ = 0.999 for both) | minibatch train loss 0.028 ± 0.001, test loss 1.84 ± 0.04, acc 75.2 ± 0.7 % | minibatch train loss 0.017 ± 0.000, test loss 2.41 ± 0.02, acc 75.9 ± 0.4 % | AMSGrad clearly better (train ≈ 0.35 vs 0.45 at 2M it) | train loss: AMSGrad better, as in paper; test acc ≈ (AMSGrad +0.7 pt); test loss worse for AMSGrad (overfitting, no augmentation) |

**Reproducibility check:** notebooks `00`–`05` were re-run top to bottom in fresh Kaggle sessions (29 Nov 2026). `00_tests`: 22/22 tests passed on a T4 GPU. `01`–`04` reproduced the committed CSVs exactly; `05` matched within seed std (tiny GPU nondeterminism). `06` was run once on a Kaggle T4 (~3 h); its executed outputs are the CSVs in `results/e6_cifarnet/`.

## Repository structure

```
optim/        Paper-faithful PaperAdam / PaperAMSGrad + functional paper_adam_step   (Yiğit)
common/       data.py, mnist_exp.py (Ahmet) · synthetic.py (Anıl) ·
              utils.py, plots.py, cifar_exp.py (Yiğit)
tests/        pytest unit tests for every module (CPU; one CUDA test is skipped without a GPU)
notebooks/    00_tests … 06_cifarnet — each runs top to bottom on Kaggle
results/      Raw CSV results per experiment (<optimizer>_seed<k>.csv, schema below)
figures/      Figures used in the report and slides (PNG + PDF)
docs/ report/ slides/
```

**CSV schema** (all experiments): `exp, optimizer, seed, lr, beta1, beta2, step, train_loss, test_loss, test_acc` (+ experiment-specific extra columns). In the synthetic experiments `train_loss` is the average regret R_t/t and `test_*` are NaN.

## How to run

All results and figures are already committed in `results/` and `figures/`, so nothing has to be re-run to inspect them. To reproduce them:

### On Kaggle (what we used)
1. Create a notebook and import the `.ipynb` from `notebooks/` (File → Import Notebook, or paste its cells).
2. **Session options → Internet: On.** Accelerator: **None** for `01`–`03` (CPU is enough), **GPU** (T4 or P100) for `00`, `04`–`06`.
   *Data:* MNIST and CIFAR-10 are downloaded automatically with torchvision. To skip the (sometimes slow) CIFAR-10 download, add a Kaggle dataset containing `cifar-10-batches-py` via **Add Input**; for MNIST, `hojjatk/mnist-dataset` or `oddrationale/mnist-in-csv` also work. `common/data.py` finds them under `/kaggle/input` automatically.
3. The first cell clones this repository (`BRANCH = "main"` by default) and adds it to `sys.path`.
4. For recorded runs use **Save Version → Save & Run All**. Outputs are written inside the cloned repo (`/kaggle/working/DeepLearning_Proje/results/…`, `…/figures/…`) and appear in the version's **Output** tab — download them into the same folders here and commit.
5. Quick smoke test: set the environment variable `QUICK=1` (or `QUICK = True` in the settings cell). QUICK outputs must not be committed.

| Notebook | Accelerator | Approx. time | Produces |
|---|---|---|---|
| `00_tests` | GPU | 2 min | optimizer correctness checks |
| `01_synthetic_online` | CPU | 20–25 min | `results/e1_synthetic_online/`, `figures/e1*.{png,pdf}` |
| `02_synthetic_stochastic` | CPU | ~25 min | `results/e2_synthetic_stochastic/`, `figures/e2.*` |
| `03_theorem1_heatmap` | CPU | ~10 min | `results/e3_theorem1/`, `figures/e3_theorem1.*`, `figures/e3_heatmap.*` |
| `04_mnist_logreg` | GPU | ~15 min | `results/e4_mnist_logreg/`, `figures/e4.*` |
| `05_mnist_mlp` | GPU | ~15 min | `results/e5_mnist_mlp/`, `figures/e5.*` |
| `06_cifarnet` | GPU | grid ≈ 20 min + 6 runs × ≈ 27 min ≈ 3 h on a T4 | `results/e6_cifarnet/`, `figures/e6.*` |

### E6 (`06_cifarnet`) settings
The settings cell at the top of the notebook controls what runs. The defaults reproduce everything:

| Goal | `RUN_GRID` | `RUN_FINAL` | `FINAL_OPTIMIZERS` |
|---|---|---|---|
| Full reproduction (throughput, grid, 6 final runs, figure) — **default** | `True` | `True` | `["amsgrad", "adam"]` |
| Final runs only, with the committed grid result `results/e6_cifarnet/best_cfgs.json` (what we ran) | `False` | `True` | `["amsgrad", "adam"]` |
| Split across two Kaggle accounts | `False` | `True` | `["amsgrad"]` on one, `["adam"]` on the other |
| Only redraw `figures/e6.*` and `summary.csv` from the committed CSVs (CPU, no training) | `False` | `False` | — |

Each final run saves a checkpoint every 5000 steps; re-running the cell after a disconnect resumes from it.

### On Google Colab
Colab works too (Runtime → Change runtime type → T4 GPU). Add this cell **before** the notebook's first cell, then Runtime → Run all:
```python
import os, subprocess
ROOT = "/content/DeepLearning_Proje"
if not os.path.exists(ROOT):
    subprocess.run(["git", "clone", "-q", "https://github.com/ybilgici/DeepLearning_Proje.git", ROOT], check=True)
os.chdir(ROOT + "/notebooks")
```
Keep the tab open: free Colab stops the runtime when the tab is closed.

### Locally
```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q tests/                   # 21 passed, 1 skipped (the CUDA test) on a CPU-only machine
pip install notebook && jupyter notebook notebooks/
```
Run the notebooks from inside `notebooks/` (they use the parent folder as the repo root). Without a GPU, `04`–`06` fall back to the CPU and are much slower.

## Optimizer implementation

`optim/optimizers.py` implements Algorithm 2 of the paper. Defaults follow the paper's analysis: **no bias correction, ε = 0, optional projection (clamp)**, step size α (constant) or α/√t. With `bias_correction=True, eps=1e-8` it matches `torch.optim.Adam` (and `amsgrad=True`) to floating-point precision (`tests/test_optimizers.py`). With ε = 0, a coordinate whose gradient has always been exactly zero (e.g. a dead ReLU) gets a zero update instead of 0/0 = NaN.

`torch.optim.Adam(amsgrad=True)` is **not** identical to the paper's AMSGrad (it applies bias correction and ε); notebook `01` compares them as an ablation.

## Deviations from the paper

| Item | Paper | Ours | Reason |
|---|---|---|---|
| Synthetic α | not given | grid {0.05, 0.1, 0.25, 0.5, 1} × {α, α/√t}; selection: lowest final R_T/T | missing detail |
| Synthetic ε / bias correction | analysis has neither | ε = 0, no bias correction, projection = clamp to [−1, 1] | follows Algorithms 1–2 |
| Synthetic seeds | — | online: deterministic (seed 0); stochastic: 5 seeds, Adam and AMSGrad see the same gradient sequence | fair comparison |
| MNIST / CIFAR α grid | not given | E4 {0.003 … 1} with α/√t; E5 {1e-4 … 1e-2}; E6 {1e-4, 3e-4, 1e-3}; β₂ ∈ {0.99, 0.999}; seed 0; selection: mean minibatch loss of the last 500 iterations | missing detail; identical budget for both optimizers |
| Real-data ε / bias correction | not given | ε = 1e-8, bias correction on (both optimizers) | standard practice |
| Seeds | single curve | 5 seeds (E2, E4, E5), 3 seeds (E6); mean ± std | project rule |
| CIFARNET iterations | ~2M | 80,000 (≈ 27 min/run on a T4), stored in `best_cfgs.json` | free-GPU compute limit |
| CIFARNET details | partly given | TF CIFAR-10 tutorial layer order, TF-style "SAME" padding, LRN(r=4, bias=1, α=0.001/9, β=0.75), no augmentation, PyTorch default init | missing details |
| Train-loss measurement (E6) | — | fixed 10k training subset, eval mode, every 1000 steps | speed |
| Framework | TensorFlow | PyTorch | — |
