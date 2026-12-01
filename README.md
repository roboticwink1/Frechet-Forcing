<div align="center">

# Fréchet Forcing

Distribution-level supervision for long-horizon streaming world models, trained from short clips.

**No teacher. No online critic. No long videos.**

[Project page](https://roboticwink1.github.io/Frechet-Forcing/) · [Paper](https://arxiv.org/abs/2610.25666) · [Demos](https://roboticwink1.github.io/Frechet-Forcing/#demos)

</div>

Streaming world models drift once a rollout runs past the clips they were trained on. Fréchet Forcing fine-tunes the model on its own rollouts, and keeps those rollouts close to real short clips in distribution.

## Demos

The same rollouts as the [project page](https://roboticwink1.github.io/Frechet-Forcing/#demos). Each grid is nine scenes from one real frame.

**Action-conditioned robot manipulation (DROID).** Nine 4,001-frame (~4.2 min) rollouts.

<video src="https://github.com/roboticwink1/Frechet-Forcing/raw/main/docs/droid_demo/grid_ultra_4001f_set1.mp4" controls muted playsinline width="100%"></video>

**Camera-controlled world exploration (Sekai).** Nine 4,001-frame (~4.2 min) rollouts.

<video src="https://github.com/roboticwink1/Frechet-Forcing/raw/main/docs/camera_demo/grid_full_4001f.mp4" controls muted playsinline width="100%"></video>

**DROID · 60s.** Nine 961-frame streaming rollouts.

<video src="https://github.com/roboticwink1/Frechet-Forcing/raw/main/docs/droid_demo/grid_60s_set1.mp4" controls muted playsinline width="100%"></video>

**Sekai · 60s.** Nine 961-frame streaming rollouts.

<video src="https://github.com/roboticwink1/Frechet-Forcing/raw/main/docs/camera_demo/grid_60s_set1.mp4" controls muted playsinline width="100%"></video>

**LingBot-World 2.0 on Sekai.** Snowy forest, 4,001 frames, same start and camera. Left: Base. Right: Fréchet Forcing.

<video src="https://github.com/roboticwink1/Frechet-Forcing/raw/main/docs/lingbot/clip0090_base_ff.mp4" controls muted playsinline width="100%"></video>

## Method

Fréchet Forcing supervises long rollouts with short real clips. Regression stays inside the recorded clip. A teacher can drift and may not take actions. Fréchet distance matches free-rollout statistics to real-data statistics past the recorded horizon.

<p align="center">
  <img src="docs/assets/fig2.png" width="920" alt="Figure 2. Fréchet Forcing supervises long rollouts with short real clips.">
</p>

The training loss is instruction following, context fidelity, and reality matching. Instruction following supervises the recorded next chunk on a regenerated history that ends on the real terminal chunk. Context fidelity matches centred latent residuals. Reality matching aligns decoded frames with real frames in a frozen DINOv2 feature space.

<p align="center">
  <img src="docs/assets/fig3.png" width="920" alt="Figure 3. Overview of Fréchet Forcing.">
</p>

The same recipe is applied to MiniWorld-1B and LingBot-World 2.0. Both are post-trained on 381-frame clips.

## Results

Numbers match the [project page](https://roboticwink1.github.io/Frechet-Forcing/#results). Each setting uses 32 held-out trajectories and the same initial frame, actions, and seed for every method. Baselines are the pretrained checkpoint (Base), continued flow matching (FM), Resampling Forcing (RF), and distribution matching distillation with a frozen copy of the backbone as teacher (DMD).

### MiniWorld on DROID

Final-bin FVD falls from 2,013.3 (Base) and 166.4 (DMD) to 72.5.

CLIP-FD ↓

| Method | 1–253 | 253–509 | 509–1k | 1k–1.8k | 1.8k–3k | 3k–4k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 38.3 | 60.9 | 104.4 | 223.4 | 356.8 | 441.7 |
| FM | 38.3 | 64.4 | 104.9 | 194.8 | 299.6 | 382.5 |
| RF | 39.8 | 91.8 | 211.5 | 323.5 | 396.4 | 435.4 |
| DMD | 33.2 | 48.9 | 52.5 | 53.4 | 51.9 | 53.3 |
| Fréchet Forcing | **30.3** | **41.7** | **38.2** | **37.9** | **38.7** | **43.0** |

FVD ↓

| Method | 1–253 | 253–509 | 509–1k | 1k–1.8k | 1.8k–3k | 3k–4k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 45.6 | 81.1 | 177.0 | 721.4 | 1,964.0 | 2,013.3 |
| FM | 43.5 | 85.8 | 163.0 | 466.7 | 1,408.0 | 1,977.0 |
| RF | 45.4 | 118.2 | 407.6 | 765.0 | 1,021.7 | 1,255.0 |
| DMD | 91.1 | 153.0 | 162.0 | 159.9 | 164.0 | 166.4 |
| Fréchet Forcing | **39.5** | **67.1** | **56.6** | **60.9** | **66.0** | **72.5** |

### Sekai, MiniWorld and LingBot-World 2.0

On LingBot-World 2.0, Fréchet Forcing has the lowest FVD in every bin. Final-bin FVD is 351.2, against 388.8 for Base.

CLIP-FD ↓ · MiniWorld

| Method | 1–253 | 253–509 | 509–1k | 1k–1.8k | 1.8k–3k | 3k–4k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 291.7 | 452.2 | 494.1 | 546.7 | 576.1 | 634.0 |
| FM | 268.6 | 433.4 | 470.1 | 499.0 | 520.4 | 544.8 |
| RF | 192.0 | 282.9 | 351.1 | 405.6 | 429.5 | 495.6 |
| DMD | 170.3 | 250.7 | 299.3 | 311.2 | 304.1 | 309.3 |
| Fréchet Forcing | **147.1** | **181.1** | **200.8** | **225.1** | **219.0** | **232.2** |

FVD ↓ · MiniWorld

| Method | 1–253 | 253–509 | 509–1k | 1k–1.8k | 1.8k–3k | 3k–4k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 375 | 1,080 | 1,108 | 1,230 | 1,198 | 1,239 |
| FM | 321 | 1,032 | 1,103 | 1,090 | 1,164 | 1,121 |
| RF | 240 | 541 | 773 | 887 | 953 | 1,051 |
| DMD | **159** | 416 | 585 | 616 | 706 | 653 |
| Fréchet Forcing | 180 | **275** | **295** | **448** | **414** | **485** |

CLIP-FD ↓ · LingBot-World 2.0

| Method | 1–253 | 253–509 | 509–1k | 1k–1.8k | 1.8k–3k | 3k–4k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 188.0 | 239.0 | 256.9 | 247.9 | 265.7 | 238.8 |
| FM | 207.3 | 278.7 | 276.9 | 289.4 | 305.5 | 285.7 |
| RF | 198.7 | 253.7 | 254.5 | 271.6 | 290.0 | 269.8 |
| DMD | **167.2** | 216.4 | 236.9 | 264.6 | 272.2 | 278.1 |
| Fréchet Forcing | 169.9 | **193.7** | **208.6** | **231.8** | **225.3** | **235.3** |

FVD ↓ · LingBot-World 2.0

| Method | 1–253 | 253–509 | 509–1k | 1k–1.8k | 1.8k–3k | 3k–4k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 332.9 | 417.2 | 383.8 | 392.8 | 389.6 | 388.8 |
| FM | 386.8 | 545.3 | 499.8 | 582.3 | 571.2 | 561.6 |
| RF | 369.9 | 530.6 | 485.4 | 509.0 | 509.4 | 501.0 |
| DMD | 302.1 | 415.2 | 480.2 | 522.4 | 519.3 | 560.7 |
| Fréchet Forcing | **285.7** | **351.1** | **356.0** | **362.7** | **372.4** | **351.2** |

### Sekai frames 2,997–4,001

Brightness and sharpness are ratios to real video (1.00 is ideal). Real-video flicker is 1.01. MW is MiniWorld. LB is LingBot-World 2.0.

| Method | MW bright. | MW sharp. | MW flicker | MW DOVER | LB bright. | LB sharp. | LB flicker | LB DOVER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0.36 | 1.36 | 1.68 | 0.148 | 0.82 | 1.41 | 1.39 | 0.205 |
| FM | 0.68 | 1.92 | 1.36 | 0.152 | 0.88 | 0.57 | 1.37 | 0.172 |
| RF | 0.33 | 0.35 | 1.71 | 0.103 | 0.94 | 0.63 | 1.37 | 0.196 |
| DMD | 2.77 | 5.77 | 1.02 | 0.095 | 0.84 | 1.93 | 1.44 | 0.204 |
| Fréchet Forcing | **0.83** | **0.78** | **0.99** | **0.205** | **1.01** | **1.17** | 1.36 | **0.287** |

### Instruction following on Sekai

Yaw correlation is over frames 1,021–1,789. Direction and gain are a counterfactual turn at frame 3,581.

| Method | MW yaw r | MW dir. % | MW gain % | LB yaw r | LB dir. % | LB gain % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0.20 | 28.1 | −6.5 | 0.86 | 90.6 | 75.2 |
| FM | 0.16 | 56.2 | 18.9 | 0.74 | 87.8 | 56.1 |
| RF | 0.10 | 50.0 | −1.8 | 0.78 | 90.6 | 58.4 |
| DMD | 0.88 | 93.8 | 83.0 | 0.82 | 93.8 | 59.8 |
| Fréchet Forcing | **0.91** | **96.9** | **89.3** | **0.87** | **96.9** | **79.2** |

### Loss ablation, MiniWorld on DROID, frames 2,997–4,001

| Method | PSNR ↑ | CLIP-FD ↓ | FVD ↓ | Sharpness | Flicker ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 8.9 | 441.7 | 2013.3 | 1.56 | 1.46 |
| FM | 10.8 | 382.5 | 1977.0 | 1.47 | 1.36 |
| w/o L_ins | 20.3 | 48.9 | 93.1 | 1.16 | 1.20 |
| w/o L_ctx | 20.5 | 80.4 | 130.0 | 1.12 | 1.13 |
| w/o L_real | 19.1 | 79.4 | 202.7 | 1.32 | 1.14 |
| Fréchet Forcing | **21.4** | **43.0** | **72.5** | **1.08** | **1.12** |

### Loss weights, MiniWorld on Sekai

Late video metrics use frames 2,997–4,001. Instruction following uses the protocol above. Equal weights are best.

| Weights (ins, ctx, real) | CLIP-FD ↓ | FVD ↓ | Sharpness | Flicker ↓ | Yaw r ↑ | Gain % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (1, 1, 1) | **232.2** | **485.0** | 0.78 | **0.99** | **0.91** | **89.3** |
| (2, 1, 1) | 335.6 | 665.7 | 0.27 | 1.33 | 0.66 | 25.0 |
| (0.5, 1, 1) | 332.9 | 793.0 | 0.57 | 1.29 | 0.71 | 43.4 |
| (1, 2, 1) | 381.8 | 880.9 | 0.25 | 1.51 | 0.55 | 13.5 |
| (1, 0.5, 1) | 294.2 | 638.5 | 0.22 | 1.26 | 0.68 | 29.9 |
| (1, 1, 2) | 393.3 | 893.3 | 0.30 | 1.37 | 0.68 | 29.4 |
| (1, 1, 0.5) | 384.5 | 854.1 | 0.17 | 1.48 | 0.50 | 14.8 |

## Analysis

Real-data statistics keep long rollouts from walking away. Regression (Base / FM) drifts. DMD still drifts, because the teacher has drifted. Fréchet Forcing matches free-rollout statistics to real data and stays beside it.

<p align="center">
  <img src="docs/assets/fig5.png" width="920" alt="Figure 5. Real-data statistical supervision constrains long-horizon distribution drift.">
</p>

## Citation

[arXiv:2610.25666](https://arxiv.org/abs/2610.25666)

```bibtex
@article{hou2026frechetforcing,
  title   = {Frechet Forcing: Training Long-Horizon Streaming World Models from Short Clips},
  author  = {Hou, Xuehan and Zhao, Yian and Yan, Yu and Guo, Hongcan and Zhao, Xiaoyan and Liu, Chang and Zhang, Jian and Chen, Jie},
  journal = {arXiv preprint arXiv:2610.25666},
  year    = {2026}
}
```

## Install

Linux, an NVIDIA GPU, Python 3.11, and a CUDA build of PyTorch. Eight GPUs are what the 225-step recipe was run with. Inference needs one.

```bash
conda create -n frechet-forcing python=3.11 -y
conda activate frechet-forcing
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt --no-build-isolation
```

Run commands from the repository root so `miniworld`, `lingbot_ff`, and `wan_ff` import.

This repo does not ship checkpoints, datasets, or pretrained VAE weights. Training expects a MiniWorld teacher checkpoint, the Wan2.2 VAE, and the DROID or Sekai clips described in `miniworld/data/`.

## Train

The paper recipe is 225 steps, 8 clips per step, learning rate `1e-6`. Launchers live in `experiments/cvpr27/`.

```bash
bash experiments/cvpr27/train_droid.sh
bash experiments/cvpr27/sekai/train_sekai.sh
bash experiments/cvpr27/lingbot/train_lingbot.sh
```

Point those scripts at your own Python and data paths before running them.
