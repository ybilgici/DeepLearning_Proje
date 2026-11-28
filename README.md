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

## Results so far

| Exp. | Setting | Adam | AMSGrad | Paper | Verdict |
|---|---|---|---|---|---|
| E1 | online, α/√t, 7M steps | x = +1.000, R_T/T = 0.199 (theory for x ≡ +1: 20/101 = 0.198) | x = −0.999, R_T/T = 0.013 | Adam stuck at +1, R_T/T ≈ 0.2; AMSGrad → −1 | ✅ reproduced |
| E2 | stochastic, 10M steps, 5 seeds | x = +0.996 ± 0.004 | x = −0.995 ± 0.003 | same | ✅ reproduced |
| E3 | Theorem 1, C ∈ {3, 5, 10}, 1M steps | x = +1; R_T/T = 0.667 / 2.000 / 5.334 = (2C−4)/3 exactly | x ≈ −1; R_T/T ≈ 0.0007 | Theorem 1 lower bound | ✅ reproduced; induction invariant `x_{3t+1}=1` observed |
| E3 | β₂ × C heatmap (40 × 40) | fails in 41.9 % of cells with β₁ = 0, **0 %** with β₁ = 0.9 | never fails | not in paper | our addition (see notebook 03) |
| E4 | MNIST logistic regression, 5000 it, 5 seeds | train 0.2477 ± 0.0005, test 0.2694 ± 0.0012, acc 92.45 % | train 0.2473 ± 0.0014, test 0.2846 ± 0.0034, acc 92.28 % | AMSGrad slightly better | ≈ tie (difference within / near seed std) |
| E5 | MNIST MLP, 5000 it, 5 seeds | train 0.0200 ± 0.0033, test 0.0841 ± 0.0044, acc 97.69 % | train 0.0135 ± 0.0016, test 0.0840 ± 0.0033, acc 97.73 % | AMSGrad slightly better | train loss lower for AMSGrad; test ≈ tie |
| E6 | CIFAR-10 CIFARNET, 3 seeds | _running_ | _running_ | AMSGrad clearly better (train ≈ 0.35 vs 0.45 at 2M it) | — |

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

### On Kaggle
1. Create a notebook and import the `.ipynb` from `notebooks/` (or paste its cells).
2. **Session options → Internet: On.** Accelerator: **None** for `01`–`03` (CPU is enough), **GPU** (T4 or P100) for `00`, `04`–`06`.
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
| `06_cifarnet` | GPU | stage 1 ≈ 2 h, stage 2 ≈ 1.5 h | `results/e6_cifarnet/`, `figures/e6.*` |

### E6 workflow (two Kaggle accounts in parallel)
1. **Stage 1 — Yiğit:** `RUN_GRID=True, RUN_FINAL=True, FINAL_OPTIMIZERS=["amsgrad"]`. Measures throughput, fixes the iteration budget (single run ≈ 30 min), runs the grid and the AMSGrad seeds. Commit `results/e6_cifarnet/best_cfgs.json` + `grid_summary.csv` **as soon as the grid finishes** (download them from the running session's Output, or from the finished version).
2. **Stage 2 — Ahmet:** after `best_cfgs.json` is on `main`, *Copy & Edit*, set `RUN_GRID=False, RUN_FINAL=True, FINAL_OPTIMIZERS=["adam"]`.
3. **Stage 3 — anyone:** after both sets of CSVs are committed, `RUN_GRID=False, RUN_FINAL=False` (CPU or locally) → `figures/e6.*`, `results/e6_cifarnet/summary.csv`.

### Locally
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests/
jupyter notebook notebooks/        # needs: pip install notebook
```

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
| CIFARNET iterations | ~2M | throughput-based budget (≈ 30 min/run), stored in `best_cfgs.json` | free-GPU compute limit |
| CIFARNET details | partly given | TF CIFAR-10 tutorial layer order, TF-style "SAME" padding, LRN(r=4, bias=1, α=0.001/9, β=0.75), no augmentation, PyTorch default init | missing details |
| Train-loss measurement (E6) | — | fixed 10k training subset, eval mode, every 1000 steps | speed |
| Framework | TensorFlow | PyTorch | — |
