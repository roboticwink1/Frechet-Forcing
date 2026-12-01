<div align="center">

# Fréchet Forcing: Distribution-Level Supervision for Long-Horizon Streaming World Models from Short Clips

**No teacher. No online critic. No long videos.**

<a href="https://roboticwink1.github.io/Frechet-Forcing/"><img src="https://img.shields.io/badge/Project-Page-111827" alt="Project page"></a>
<a href="https://arxiv.org/abs/2610.25666"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b" alt="arXiv"></a>
<a href="https://roboticwink1.github.io/Frechet-Forcing/#demos"><img src="https://img.shields.io/badge/Demos-Watch-214d3a" alt="Demos"></a>

</div>

Streaming world models drift once a rollout runs past the clips they were trained on. Fréchet Forcing fine-tunes the model on its own rollouts and keeps those rollouts close to real short clips. On MiniWorld · DROID, final-bin FVD drops from 2,013.3 to **72.5**.

## Demos

Previews below are a few seconds from the rollouts. Click a preview, or open the [project page](https://roboticwink1.github.io/Frechet-Forcing/#demos), for the full video.

| DROID · 4,001 frames | Sekai · 60s | LingBot · Sekai |
| :---: | :---: | :---: |
| [![DROID, marker and mug](docs/assets/demo_droid.gif)](https://roboticwink1.github.io/Frechet-Forcing/droid_demo/clips/grid_ultra_4001f_set1/cell_00_ep55006.mp4) | [![Sekai, twilight coast](docs/assets/demo_sekai.gif)](https://roboticwink1.github.io/Frechet-Forcing/camera_demo/clips/grid_60s_set1/cell_04_00700200003_0048481_0050281.mp4) | [![LingBot, snowy forest](docs/assets/demo_lingbot.gif)](https://roboticwink1.github.io/Frechet-Forcing/lingbot/clip0090_base_ff.mp4) |
| Remove the blue marker from the red mug. | Twilight coastline. | Snowy forest. Left: Base. Right: ours. |
| [![DROID, container in the sink](docs/assets/demo_droid_sink.gif)](https://roboticwink1.github.io/Frechet-Forcing/droid_demo/clips/grid_ultra_4001f_set1/cell_01_ep55121.mp4) | [![Sekai, alpine lake](docs/assets/demo_sekai_lake.gif)](https://roboticwink1.github.io/Frechet-Forcing/camera_demo/clips/grid_60s_set1/cell_02_00500100003_0001050_0002850.mp4) | [![LingBot, snowy bridge](docs/assets/demo_lingbot_bridge.gif)](https://roboticwink1.github.io/Frechet-Forcing/lingbot/clip0085_base_ff.mp4) |
| Put the white container in the sink. | Snowy alpine lake. | Snowy bridge. Left: Base. Right: ours. |
| [![DROID, stacked blocks](docs/assets/demo_droid_blocks.gif)](https://roboticwink1.github.io/Frechet-Forcing/droid_demo/clips/grid_ultra_4001f_set1/cell_08_ep57090.mp4) | [![Sekai, palm shoreline](docs/assets/demo_sekai_palm.gif)](https://roboticwink1.github.io/Frechet-Forcing/camera_demo/clips/grid_60s_set1/cell_05_00100100003_0005582_0007382.mp4) | [![LingBot, village path](docs/assets/demo_lingbot_village.gif)](https://roboticwink1.github.io/Frechet-Forcing/lingbot/clip0125_base_ff.mp4) |
| Stack the green, orange, and navy blocks. | Tropical palm shoreline. | Village path. Left: Base. Right: ours. |

## Method

Short real clips are the only supervision. Regression never leaves the recorded horizon. A teacher can drift, and may not take actions. Fréchet distance matches the free rollout to real-data statistics past that horizon.

<p align="center">
  <img src="docs/assets/fig2.png" width="920" alt="Figure 2. Fréchet Forcing supervises long rollouts with short real clips.">
</p>

The loss is instruction following, context fidelity, and reality matching.

<p align="center">
  <img src="docs/assets/fig3.png" width="920" alt="Figure 3. Overview of Fréchet Forcing.">
</p>

The same recipe post-trains MiniWorld-1B and LingBot-World 2.0 on 381-frame clips.

## Results

Final bin, frames 3k–4k. Same initial frame, actions, and seed for every method. The full bin-by-bin tables are on the [project page](https://roboticwink1.github.io/Frechet-Forcing/#results).

| Setting | Metric | Base | DMD | Fréchet Forcing |
| --- | --- | ---: | ---: | ---: |
| DROID · MiniWorld | FVD ↓ | 2,013.3 | 166.4 | **72.5** |
| DROID · MiniWorld | CLIP-FD ↓ | 441.7 | 53.3 | **43.0** |
| Sekai · MiniWorld | FVD ↓ | 1,239 | 653 | **485** |
| Sekai · MiniWorld | CLIP-FD ↓ | 634.0 | 309.3 | **232.2** |
| Sekai · LingBot | FVD ↓ | 388.8 | 560.7 | **351.2** |
| Sekai turn, direction | MiniWorld / LingBot | 28.1 / 90.6 | 93.8 / 93.8 | **96.9 / 96.9** |

## Analysis

Regression walks away from real data. DMD still drifts, because the teacher has drifted. Fréchet Forcing stays beside the real distribution.

<p align="center">
  <img src="docs/assets/fig5.png" width="920" alt="Figure 5. Real-data statistical supervision constrains long-horizon distribution drift.">
</p>

## Install

Linux, an NVIDIA GPU, and Python 3.11. The 225-step recipe was run on 8 GPUs. Inference needs one.

```bash
conda create -n frechet-forcing python=3.11 -y
conda activate frechet-forcing
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt --no-build-isolation
```

Run commands from the repository root. Checkpoints, datasets, and the Wan2.2 VAE are not in this repo.

```bash
bash experiments/cvpr27/train_droid.sh
bash experiments/cvpr27/sekai/train_sekai.sh
bash experiments/cvpr27/lingbot/train_lingbot.sh
```

Point those scripts at your own Python and data paths before running them.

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
