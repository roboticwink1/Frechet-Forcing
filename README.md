<div align="center">

# Fréchet Forcing

Distribution-level supervision for long-horizon streaming world models, trained from short clips.

**No teacher. No online critic. No long videos.**

[Project page](https://roboticwink1.github.io/Frechet-Forcing/) · [Demos](https://roboticwink1.github.io/Frechet-Forcing/#demos)

</div>

<p align="center">
  <a href="https://roboticwink1.github.io/Frechet-Forcing/#demos">
    <img src="docs/assets/fig_teaser.png" width="920" alt="Long-horizon rollouts on DROID and Sekai">
  </a>
</p>

<p align="center">
  <sub>Click the figure to open the project page. Videos play there: 4,001-frame DROID manipulation, Sekai camera exploration, and LingBot comparisons.</sub>
</p>

Streaming world models drift once a rollout runs past the clips they were trained on. Fréchet Forcing fine-tunes the model on its own rollouts, and keeps those rollouts close to real short clips in distribution. On MiniWorld · DROID, final-bin FVD drops from **2,013.3** (base) and **166.4** (DMD) to **72.5**.

## Demos

The project page is the place to watch. It includes:

- **DROID**, action-conditioned, 4,001 frames and 60-second rollouts
- **Sekai**, camera-controlled exploration over the same horizons
- **LingBot**, side-by-side comparisons on Sekai

A few files, if you want them directly:

| Clip | What it shows |
| --- | --- |
| [DROID mug / marker](docs/droid_demo/clips/grid_ultra_4001f_set1/cell_00_ep55006.mp4) | 4,001-frame manipulation |
| [Sekai twilight coast](docs/camera_demo/clips/grid_60s_set1/cell_04_00700200003_0048481_0050281.mp4) | 60-second camera rollout |
| [LingBot snowy forest](docs/lingbot/clip0090_base_ff.mp4) | Base beside Fréchet Forcing |

## Method

<p align="center">
  <img src="docs/assets/fig_schematic.png" width="920" alt="Fréchet Forcing training schematic">
</p>

Three losses, all computed from short real clips:

- **Instruction following.** The model predicts the next chunk on a self-generated history, with the last real chunk spliced back in so the boundary stays clean.
- **Context fidelity.** Latent moments of the rollout tail stay close to the clip’s own ground-truth window.
- **Reality matching.** Decoded frames stay on the natural-image manifold under a frozen DINOv2 encoder.

The same recipe is applied to MiniWorld-1B and LingBot-World.

## Results

MiniWorld · DROID, final bin:

| Method | FVD |
| --- | ---: |
| Base | 2013.3 |
| DMD | 166.4 |
| Fréchet Forcing | **72.5** |

MiniWorld · Sekai, final bin: CLIP-FD **232.2**, FVD **485**. Full tables and the LingBot results are on the [project page](https://roboticwink1.github.io/Frechet-Forcing/#results).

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
