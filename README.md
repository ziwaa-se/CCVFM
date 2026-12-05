<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg">
  <img src="assets/logo_light.svg" alt="CCVFM" width="100%">
</picture>

# Coreset-Induced Conditional Velocity Flow Matching

**Hierarchical flow matching usually starts its inner flow from pure noise. CCVFM starts it from a closed-form coreset of the data, so the network only has to learn a small correction.**

[![Project Page](https://img.shields.io/badge/Project-Page-2a78d6.svg)](https://ziwaa-se.github.io/CCVFM/)
[![arXiv](https://img.shields.io/badge/arXiv-2605.12951-b31b1b.svg)](https://arxiv.org/abs/2605.12951)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://arxiv.org/abs/2605.12951)
[![Poster](https://img.shields.io/badge/Poster-NeurIPS%202026-cfb991.svg)](https://neurips.cc/media/PosterPDFs/NeurIPS%202026/154272.png)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c)

[Zihua She](mailto:she8@purdue.edu)<sup>1</sup> · [Jianxi Su](mailto:jianxi.su@uga.edu)<sup>2</sup> · [Xiao Wang](mailto:wangxiao@purdue.edu)<sup>1</sup>
<br><sup>1</sup>Department of Statistics, Purdue University · <sup>2</sup>Terry College of Business, University of Georgia

</div>

<p align="center"><img src="assets/method.png" width="100%"></p>
<p align="center"><sub><b>CCVFM in one picture.</b> (a) Stage I compresses the data into weighted coreset atoms. (b) Stage II samples the induced velocity law in closed form, with no network. (c) Stage III learns only the small remaining correction.</sub></p>

## Highlights

- **3× lower FID with 10× fewer steps than HRF2 on MNIST.** CCVFM reaches FID<sub>50k</sub> **0.75 at 51 NFE**. The best HRF2 result is 2.57 at 500 NFE.
- **Same network, informed source.** On ImageNet-32, with HRF2's U-Net and FID protocol, FID drops by **38% at 11 NFE** and **24% at 21 NFE**.
- **A direct MNIST comparison.** With the same network and the same 80k-step budget, CCVFM reaches FID<sub>50k</sub> **2.60 ± 0.22** at 11 NFE; a Gaussian-source run reaches **10.74**.
- **Stage I is cheap.** The coreset surrogate of CIFAR-10 (K = 10,000) takes **95 s on one GPU**, and ImageNet-32 (1.28M images) takes **6 min**. That is under 1% of the training budget.
- **Stage II needs no network.** Sampling from the surrogate is a categorical draw plus a Gaussian draw, in closed form.
- **It comes with theory.** The source-to-target transport cost CCVFM's network must learn shrinks as $O(K^{-1/d})$ under the Stage-I compression assumption. With a Gaussian source this cost stays bounded below by a constant, however large K or n is.
- **The results reproduce.** Five sampling seeds give MNIST FID<sub>50k</sub> **0.772 ± 0.011**. Retraining from scratch with a new seed gives **0.747**.

<table>
<tr>
<td align="center" width="25%"><img src="assets/samples_mnist_nfe51.png" width="100%"><br><b>MNIST</b><br>FID<sub>50k</sub> <b>0.75</b></td>
<td align="center" width="25%"><img src="assets/samples_cifar10_nfe51.png" width="100%"><br><b>CIFAR-10</b><br>FID<sub>50k</sub> <b>6.35</b></td>
<td align="center" width="25%"><img src="assets/samples_imagenet32_nfe51.png" width="100%"><br><b>ImageNet-32</b><br>FID<sub>50k</sub> <b>8.76</b></td>
<td align="center" width="25%"><img src="assets/samples_celebahq256_nfe51.png" width="100%"><br><b>CelebA-HQ 256</b><br>FID<sub>28k</sub> <b>4.17</b></td>
</tr>
</table>
<p align="center"><sub>Uncurated samples; the same pools were used to compute the reported FIDs.</sub></p>

<p align="center"><img src="assets/fid_vs_nfe.png" width="95%"></p>

---

## How it works

A flow-matching model regresses the velocity $V = X_1 - X_0$ of the straight path $X_t=(1-t)X_0+tX_1$. The squared loss keeps only the conditional mean $\mathbb E[V\mid X_t]$. Hierarchical rectified flow (HRF2) instead learns the full conditional law $\pi(v\mid x_t,t)$ with a second flow in velocity space, but that inner flow starts from $\mathcal N(0,I)$ and must learn the whole noise-to-data transport. CCVFM keeps the hierarchy and replaces the inner source.

| | What happens | Learned parameters |
|---|---|---|
| **Stage I: coreset** | An entropic-Sinkhorn coreset compresses the data into $K$ weighted atoms. Each atom is lifted to a Gaussian with a low-rank-plus-diagonal covariance, giving the surrogate $\tilde\rho_1=\sum_k w_k\,\mathcal N(\mu_k,\Sigma_k)$. | no network (seconds to minutes) |
| **Stage II: closed-form velocity law** | Plugging $\tilde\rho_1$ into $\pi(v\mid x_t,t)\propto\rho_0(x_t-tv)\,\rho_1(x_t+(1-t)v)$ gives an explicit $K$-component Gaussian mixture $\tilde\pi(v\mid x_t,t)$. At $t=0$ it is simply $\tilde\rho_1(x_0+v)$. | none (one categorical draw plus one Gaussian draw) |
| **Stage III: correction flow** | A network $f_\theta(v,\tau,x_t,t)$ is trained by flow matching in velocity space. The source $V_0$ is drawn through the mixture representation of $\tilde\pi(\cdot\mid x_t,t)$ (a component label, then a Gaussian), and the target is $V_1=X_1-X_0$. The network therefore learns a small surrogate-to-target residual. In our experiments the label is anchored to the training image; theoretical properties of related anchored couplings are analyzed in Wang, She & Su, *Optimal Estimation for Flow Matching via Coreset Induced Coupling* (submitted to the Annals of Statistics). | the correction network |

**Sampling ($J=1$, the recommended setting).** Draw $x_0\sim\mathcal N(0,I)$ and $v\sim\tilde\pi(\cdot\mid x_0,0)$. Then take $L$ Euler steps $v\leftarrow v+\tfrac1L f_\theta(v,\ell/L,x_0,0)$ and return $x_0+v$. The total cost is NFE $=L+1$, counting the closed-form draw as one.

<details>
<summary><b>Theory in two statements</b> (see the paper for the precise assumptions)</summary>

Define the correction task at the generation boundary as $D(Q)=\big(\mathbb E_{X_0}W_2^2(Q(\cdot\mid X_0,0),\,\pi(\cdot\mid X_0,0))\big)^{1/2}$.

1. **Transport-task reduction.** $D(Q_{\mathrm{CCVFM}})=W_2(\rho_1,\tilde\rho_1)\le C_Q K^{-1/d}$ under the Stage-I compression assumption. For the Gaussian source, $D(Q_{\mathrm{HRF2}})\ge\sqrt d\,(\sqrt{\sigma_1^2+1}-1)$, a positive constant in $K$ and $n$. Under flattening conditions on the learned field, the Euler budget needed to reach a given accuracy scales with $D(Q)^2$.
2. **Training-target scale.** For $V_0\sim\tilde\pi(\cdot\mid C)$ drawn independently of $V_1$ given $C$, $\mathbb E[\|V_1-V_0\|^2\mid C]=\mathrm{tr}\,\Sigma_\pi+\mathrm{tr}\,\Sigma_{\mathrm{sur}}+\|\mu_\pi-\mu_{\mathrm{sur}}\|^2$. For an independent Gaussian source it equals $\mathrm{tr}\,\Sigma_\pi+\|\mu_\pi\|^2+d$, which pays the cross-mode spread plus $d$. A similar conditioning argument applies to other designs of the label draw.

</details>

---

## Quickstart

```bash
git clone https://github.com/ziwaa-se/CCVFM.git && cd CCVFM
pip install -e .            # installs the small `ccvfm` package (torch, numpy, scipy, matplotlib)
python -m pytest -q tests   # checks the closed forms against dense / Monte-Carlo references
```

### CCVFM in 15 lines

```python
import torch
from ccvfm import fit_coreset_gmm, ccvfm_loss, sample, MLPCorrection

x = ...                                        # (n, d) training data

gmm = fit_coreset_gmm(x, K=64, rank=1)         # Stage I: Sinkhorn coreset + low-rank GMM
x_fast = sample(None, gmm, 10_000)             # Stage II: closed form, zero network evaluations

net = MLPCorrection(dim=x.shape[1])            # Stage III: learn only the residual
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for step in range(5000):
    loss = ccvfm_loss(net, gmm, x[torch.randint(len(x), (512,))])
    opt.zero_grad(); loss.backward(); opt.step()

x_gen = sample(net, gmm, 10_000, L=4)          # 4 network evaluations
```

`ccvfm_loss(..., source="gaussian")` trains the HRF2 baseline with the same network, which makes comparisons one argument away. The package is dimension-agnostic, and the low-rank covariance keeps every operation $O(Kdr)$.

### Two runnable examples

| Example | What you get | Cost |
|---|---|---|
| [`examples/toy2d.py`](examples/toy2d.py) | Stage I → II → III on three 2D targets, compared against a Gaussian-source (HRF2) network with the same budget | a few minutes, CPU is fine |
| [`examples/mnist_quickstart.py`](examples/mnist_quickstart.py) | full pipeline on MNIST (K = 1000, r = 30, 80k steps) with sample grids and FID<sub>50k</sub>; our run gives **2.40 at 11 NFE** | ~40 min on one GPU |

<p align="center"><img src="assets/toy2d_pipeline.png" width="100%"></p>
<p align="center"><sub>Output of <code>examples/toy2d.py</code>. With 1–2 network evaluations, CCVFM is 7–28× closer to the target (sliced W<sub>2</sub>) than the same network trained from a Gaussian source. In 2D the closed-form Stage II draw alone is already close to the target.</sub></p>

---

## Results

All FIDs use InceptionV3 pool features. FID<sub>50k</sub> compares 50k samples against the 50k training images (the HRF2 protocol). NFE counts correction-network evaluations plus one for the closed-form Stage II draw. Raw CSVs are in [`results/`](results/).

<table>
<tr><td valign="top">

**MNIST** (K = 2000, r = 50)

| Method | NFE | FID<sub>50k</sub> |
|---|---:|---:|
| Rectified Flow | 100 | 5.56 |
| HRF2 | 100 | 2.59 |
| HRF2 | 500 | 2.57 |
| **CCVFM** | 11 | 2.88 |
| **CCVFM** | 21 | **1.09** |
| **CCVFM** | 51 | **0.75** |

</td><td valign="top">

**ImageNet-32** (K = 5000, r = 80)

| Method | NFE | FID<sub>50k</sub> |
|---|---:|---:|
| HRF2 | 11 | 20.29 |
| **CCVFM** | 11 | **12.55** |
| HRF2 | 21 | 12.49 |
| **CCVFM** | 21 | **9.51** |
| HRF2 | 51 | 9.02 |
| **CCVFM** | 51 | **8.76** |

</td></tr>
<tr><td valign="top">

**CIFAR-10** (K = 10000, r = 80)

| Method | NFE | FID<sub>50k</sub> |
|---|---:|---:|
| DDPM | 1000 | 3.17 |
| Flow Matching | adaptive | 6.35 |
| Consistency Model | 1 | 8.70 |
| **CCVFM** | 11 | 9.66 |
| **CCVFM** | 21 | 7.24 |
| **CCVFM** | 51 | **6.35** |

</td><td valign="top">

**CelebA-HQ 256** (DC-AE latent, K = 10000, r = 128)

| Method | NFE | FID<sub>28k</sub> |
|---|---:|---:|
| DDPM | 1000 | 7.03 |
| ADM | 1000 | 5.11 |
| LDM-4 | 200 | 5.11 |
| **CCVFM-B** (DiT-B) | 51 | 5.59 |
| **CCVFM-L** (DiT-L) | 51 | **4.17** |

</td></tr>
</table>

<sub>Baselines are quoted from their papers (MNIST and ImageNet-32 HRF2/RF rows from HRF2, Table 7). The CIFAR-10 and CelebA baselines are shown for context and differ in protocol or architecture. See the paper for the complete tables.</sub>

### CCVFM vs. a Gaussian source on MNIST

<p align="center"><img src="assets/source_ablation.png" width="60%"></p>

We train the same correction U-Net on MNIST with the same budget (80k steps, surrogate K = 1000, r = 30), using the CCVFM recipe or a Gaussian inner source $\mathcal N(0,I)$ (HRF2).

| Method | FID<sub>50k</sub> @ 6 NFE | @ 11 NFE | @ 21 NFE |
|---|---:|---:|---:|
| Gaussian $\mathcal N(0,I)$ (HRF2), 2 seeds | 17.17 | 10.74 | 9.94 |
| **CCVFM**, 5 seeds | **3.25 ± 0.31** | **2.60 ± 0.22** | **2.86 ± 0.36** |

Raw numbers: [`results/mnist_source_ablation.csv`](results/mnist_source_ablation.csv).

---

## Additional experiments from the review

These experiments were added in our public responses to the NeurIPS 2026 reviewers. The code is in [`experiments/rebuttal/`](experiments/rebuttal/) and the raw numbers are in [`results/review/`](results/review/). They use deliberately lightweight budgets, so absolute values are not comparable to the main tables.

**Both identities of Theorem 3 hold numerically.** Monte-Carlo estimates of the training-target second moment $\mathbb E\|V_1-V_0\|^2$ at $t=0$, against the closed forms $\mathrm{tr}\,\Sigma_\pi+\mathrm{tr}\,\Sigma_{\mathrm{sur}}+\|\mu_\pi-\mu_{\mathrm{sur}}\|^2$ (surrogate source, Thm 3(i)) and $\mathbb E\|V_1\|^2+d$ (Gaussian source, Thm 3(ii)):

| Dataset ($d$) | Surrogate: measured | Thm 3(i) | Gaussian: measured | Thm 3(ii) | Gaussian / surrogate |
|---|---:|---:|---:|---:|---:|
| ring-6 (2) | 8.171 | 8.158 | 8.088 | 8.074 | 1.0 |
| moons (2) | 9.400 | 9.426 | 9.618 | 9.618 | 1.0 |
| pinwheel (2) | 4.993 | 4.988 | 6.508 | 6.486 | 1.3 |
| checkerboard (2) | 5.307 | 5.318 | 6.683 | 6.672 | 1.3 |
| helix (3) | 4.668 | 4.677 | 8.344 | 8.344 | 1.8 |
| MNIST (784) | **105.5** | 105.4 | 1655.2 | 1655.6 | **15.7** |
| CIFAR-10 (3072) | **1528.4** | 1523.2 | 6929.2 | 6929.0 | **4.5** |

Measurements and theory agree to 0.03–0.3%. On the image benchmarks the surrogate source shrinks the regression target by 16× (MNIST) and 4.5× (CIFAR-10); on the low-dimensional toys the gain is small, consistent with the dimension-proportional Gaussian term $d$ mattering in high ambient dimension.

**Returns diminish beyond r ≈ 30–50.** MNIST, K = 1000, 80k steps, FID<sub>50k</sub> (mean ± std over 3 training seeds; 5 for r = 30). The full-rank arm uses $\sigma^2=0$, $L=U\Lambda^{1/2}$.

| r | 6 NFE | 11 NFE | 21 NFE |
|---:|---:|---:|---:|
| 10 | 3.18 ± 0.06 | 3.47 ± 0.59 | 4.35 ± 0.89 |
| 30 | 3.25 ± 0.31 | 2.60 ± 0.22 | 2.86 ± 0.36 |
| 50 | 3.14 ± 0.45 | 2.38 ± 0.11 | 2.60 ± 0.13 |
| 200 | 3.22 ± 0.33 | 2.36 ± 0.18 | 2.64 ± 0.14 |
| 784 (full) | 2.90 ± 0.37 | 2.40 ± 0.16 | 2.82 ± 0.24 |

**A KDE source (K = n) loses the low-NFE regime.** With $h=0.05$ the KDE source gives FID<sub>50k</sub> 68–82 at 6 NFE and is seed-unstable at 21 NFE (2.1 vs 34.9); $h=0.2$ is uniformly worse (12–36). In an equal-reference 1-NN check (10k generated vs 10k train and 10k test images), KDE samples sit 13% closer to training than to held-out data (4.02 vs 4.65), against 5% for the coreset surrogate (4.35 vs 4.58).

**Compression follows an effective dimension.** Log-log slopes of the surrogate gap against K:

| Target | Diagnostic | Slope | Reference |
|---|---|---:|---|
| thin circle (2D) | sliced W<sub>2</sub> | −0.503 ± 0.013 | $K^{-1/2}$ |
| two moons (2D) | sliced W<sub>2</sub> | −0.467 ± 0.016 | $K^{-1/2}$ |
| helix (curve in 3D) | sliced W<sub>2</sub> | −0.44 ± 0.02 | nominal $-1/3$ |
| MNIST | transport-cost proxy | −0.162 | $\hat d_{\mathrm{eff}}\approx 12$ (nominal 784) |
| CIFAR-10 | transport-cost proxy | −0.136 | $\hat d_{\mathrm{eff}}\approx 15$ (nominal 3072) |

**Stage I is cheap** (one GPU, coreset iterations plus covariance fits, excluding data loading):

| Dataset | n | K | r | Wall-clock | Peak GPU memory |
|---|---:|---:|---:|---:|---:|
| MNIST | 60k | 2,000 | 30 | 10 s | 1.6 GB |
| CIFAR-10 | 50k | 10,000 | 80 | 95 s | 6.6 GB |
| ImageNet-32 | 1.28M | 5,000 | 60 | 350 s | 22.9 GB |

Wall-clock grows near-linearly in K (2 → 20 s on MNIST and 7 → 95 s on CIFAR-10 over a 16× range), well under 1% of the Stage III training time.

**Error bars.** On the MNIST headline checkpoint, 5 sampling seeds give FID<sub>50k</sub> 2.958 ± 0.032 / 1.136 ± 0.017 / **0.772 ± 0.011** at 11 / 21 / 51 NFE. Re-training the whole pipeline with a different Stage III seed gives 2.994 / 1.125 / **0.747**.

---

## Reproducing the paper

The exact scripts behind every number live in [`experiments/`](experiments/). [`experiments/README.md`](experiments/README.md) lists the commands, the expected output files and the provenance of each headline number. SLURM templates are in [`slurm/`](slurm/). Each run below fits on one 80 to 96 GB GPU.

| Dataset | Command (from `experiments/`) | GPU time | Expected |
|---|---|---|---|
| MNIST | `python prepare_mnist.py && python mnist_pixel_ccvfm.py` | ~1 h | FID<sub>50k</sub> 0.75 @ 51 NFE |
| CIFAR-10 | `cifar10_pixel_hrf2_ccvfm.py` (400k steps), then `resume_cifar10_pixel_hrf2_ccvfm.py` (to 720k) | ~24 h + ~20 h | FID<sub>50k</sub> 6.35 @ 51 NFE |
| ImageNet-32 | `imagenet32_pixel_hrf2_ccvfm.py` | ~25 h | FID<sub>50k</sub> 8.76 @ 51 NFE |
| CelebA-HQ 256 | `celebahq_dcae_dit_cfg.py` (continue with `resume_celebahq_dcae_dit_cfg.py` if your wall-clock limit is < 52 h), then `eval_celebahq_dcae_dit_cfg.py` | ~52 h + ~4 h | FID 4.17 @ 51 NFE (w = 0) |

The review-period experiments (theory checks, rank and KDE ablations, compression scaling, Stage-I cost) have their own commands in [`experiments/rebuttal/README.md`](experiments/rebuttal/README.md).

Every script accepts `--smoke` for a few-minute end-to-end check. Datasets (torchvision MNIST/CIFAR-10, Hugging Face ImageNet-32 and CelebA-HQ) and the DC-AE autoencoder download automatically on first use.

## Repository layout

```
ccvfm/          small, documented, dimension-agnostic implementation (the thing to import)
  coreset.py      Stage I   Sinkhorn coreset + closed-form PPCA lift
  gmm.py          low-rank GMM with Woodbury densities / sampling
  velocity.py     Stage II  closed-form conditional velocity law and source draws
  flow.py         Stage III loss + nested J x L sampler
  nets.py         reference MLP / U-Net correction networks, EMA
  metrics.py      sliced W2, Inception FID
examples/       toy2d.py, mnist_quickstart.py
experiments/    the paper scripts (MNIST, CIFAR-10, ImageNet-32, CelebA-HQ) + evaluation
  rebuttal/       the additional experiments from the review (theory checks, ablations, cost)
slurm/          job templates for the experiments
results/        CSVs behind every reported number (review-period results in results/review/)
tests/          correctness tests for ccvfm/
tools/          figure generation for this README
docs/           project homepage (GitHub Pages)
```

## Citation

```bibtex
@inproceedings{she2026ccvfm,
  title     = {Coreset-Induced Conditional Velocity Flow Matching},
  author    = {She, Zihua and Su, Jianxi and Wang, Xiao},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  note      = {arXiv:2605.12951}
}
```

## Acknowledgements

The dual-branch U-Net in `experiments/hrf_models/` is taken from Hierarchical Rectified Flow (Zhang, Yan, Schwing & Zhao, ICLR 2025) and is itself built on OpenAI's [guided-diffusion](https://github.com/openai/guided-diffusion) (MIT). The CelebA-HQ experiments use the [DC-AE](https://github.com/mit-han-lab/efficientvit) autoencoder through `diffusers`. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

MIT. See [LICENSE](LICENSE).
