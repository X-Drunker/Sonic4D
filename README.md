# Sonic4D: Spatial Audio Generation for Immersive 4D Scene Exploration (AAAI 2026)

**Authors:** Siyi Xie, Hanxin Zhu, Xinyi Chen, Tianyu He, Xin Li, Zhibo Chen  
[![arXiv](https://img.shields.io/badge/arXiv-2506.15759-b31b1b.svg)](https://arxiv.org/abs/2506.15759) [![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://X-Drunker.github.io/Sonic4D-project-page/)

## TL;DR

**Sonic4D** is a novel training-free framework that enables **spatial audio generation** for immersive exploration of **4D scenes**. It provides plausible spatial audio that varies across different **viewpoints** and **timestamps**.

<img src="assets/pipeline.png" alt="Pipeline of Sonic4D" style="max-width: 1000px; width: 100%; height: auto;"/>

## Dependencies and Installation

```shell
git clone https://github.com/X-Drunker/Sonic4D.git
cd Sonic4D
conda create -n sonic4d python=3.10
conda activate sonic4d 
pip install -r requirements.txt
pip install gpuRIR/
```

If "ModuleNotFoundError: No module named 'torchvision.transforms.functional_tensor'" happens, change .../envs/sonic4d/lib/python3.10/site-packages/pytorchvideo/transforms/augmentations.py line 9
```python
import torchvision.transforms.functional_tensor as F_t
```
into
```python
import torchvision.transforms.functional as F_t
```
## Usage

Users take a reference video and a curated camera trajectory as input; Sonic4D then synthesizes a new video from the requested viewpoint while generating matching spatial audio. The system utilizes many pretrained components and the checkpoints referenced in the [following sections](#model-checkpoints).

### GPU memory requirements
We recommend a single GPU with ≥ 24 GB of memory and do not currently support multi‑GPU inference. If your card has precisely 24 GB, consider setting `--low_gpu_memory_mode` to avoid out‑of‑memory failures.

### Data Preparation

#### Video (required)
We rely on TrajectoryCrafter for 4D video generation. The recommended input video has:
- 49 frames
- 16:9 aspect ratio

If your clip deviates from these dimensions, TrajectoryCrafter will resample frames and resolution accordingly. For example, longer videos require you to manually adjust the sampling stride via `--stride`. Refer to the [TrajectoryCrafter](https://github.com/TrajectoryCrafter/TrajectoryCrafter/blob/main/docs/config_help.md) repository for further configuration options.

#### Camera trajectory (required)
TrajectoryCrafter exposes a camera pose interface (theta, phi, r, x, y) so you can describe the desired camera trajectory. See the official [TrajectoryCrafter](https://github.com/TrajectoryCrafter/TrajectoryCrafter/blob/main/docs/config_help.md) docs for all available trajectory formats.

#### Audio (optional)
For silent videos, we synthesize mono audio using [MMAudio](https://github.com/hkchengrex/MMAudio). If the input video already contains mono audio, Sonic4D preserves the original track by default. Add `--regenerate_audio` to forcibly regenerate audio.

### Running
Inference is as simple as
```shell
sh run.sh
```
Most of Sonic4D's runtime flags can be tuned inside that script. Here are the commonly tweaked options:

| Flag | Default | Explanation |
| --- | --- | --- |
| `--audio_prompt`, `--audio_negative_prompt` | `''` | (Negative) prompts for video-to-audio generation; see the official [MMAudio](https://github.com/hkchengrex/MMAudio) repository for details. |
| `--camera` | `traj` | Camera pose type, either `traj` or `target`. see the official [TrajectoryCrafter](https://github.com/TrajectoryCrafter/TrajectoryCrafter/blob/main/docs/config_help.md) repository for details.|
| `--target_pose`, `--traj_txt` | `None` | Primary inputs that define the camera trajectory; see the official [TrajectoryCrafter](https://github.com/TrajectoryCrafter/TrajectoryCrafter/blob/main/docs/config_help.md) repository for details. |
| `--src_traj_scale`, `--rsv_traj_scale` | `1.0` | Scale factors for the source and receiver trajectories. |
| `--low_gpu_memory_mode` | `False` | Enable when GPU memory is close to the minimum requirement. |
| `--mic_pattern` | `omni` | Microphone polar pattern (`omni` or `card`); see the official [gpuRIR](https://github.com/DavidDiazGuerra/gpuRIR) repository for details. |
| `--simulation_points` | `44100` | Number of samples used when splitting the source and camera paths for RIR computation. |

## Model checkpoints

The default checkpoint layout mirrors the tree below:
```
checkpoints/
├── groundinggpt/
│   ├── blip2_pretrained_flant5xxl.pth
│   ├── eva_vit
│   │   └── eva_vit_g.pth
│   ├── groundinggpt
│   ├── imagebind
│   │   └── imagebind_huge.pth
│   └── vits
├── mmaudio/
│   ├── ext_weights
│   └── weights
├── TrajectoryCrafter/
│   ├── CogVideoX-Fun-V1.1-5b-InP
│   ├── DepthCrafter
│   ├── TrajectoryCrafter
│   ├── blip2-opt-2.7b
│   └── stable-video-diffusion-img2vid
```

Typically just run
```shell
python download/download_checkpoints.py
```
to build the tree and download every checkpoint. Any checkpoints stored outside this layout must be pointed to manually when running inference.

### External checkpoint sources
- [blip2_pretrained_flant5xxl.pth](https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/blip2_pretrained_flant5xxl.pth)
- [eva_vit](https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth)
- [imagebind_huge.pth](https://huggingface.co/DAMO-NLP-SG/Video-LLaMA-2-7B-Pretrained/blob/main/imagebind_huge.pth)
- [groundinggpt](https://huggingface.co/zwli/GroundingGPT/tree/main)
- [TrajectoryCrafter](https://huggingface.co/TrajectoryCrafter/TrajectoryCrafter)
- [blip2-opt-2.7b](https://huggingface.co/Salesforce/blip2-opt-2.7b)
- [CogVideoX-Fun-V1.1-5b-InP](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.1-5b-InP)
- [DepthCrafter](https://huggingface.co/tencent/DepthCrafter)
- [stable-video-diffusion-img2vid](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid)
- [mmaudio](https://huggingface.co/hkchengrex/MMAudio)

## Related Projects
Many thanks to:
- [GroundingGPT](https://github.com/lzw-lzw/GroundingGPT)
- [TrajectoryCrafter](https://github.com/TrajectoryCrafter/TrajectoryCrafter)
- [MMAudio](https://github.com/hkchengrex/MMAudio)
- [gpuRIR](https://github.com/DavidDiazGuerra/gpuRIR)
## BibTeX
```
@article{xie2025sonic4d,
  title={Sonic4D: Spatial Audio Generation for Immersive 4D Scene Exploration},
  author={Xie, Siyi and Zhu, Hanxin and He, Tianyu and Li, Xin and Chen, Zhibo},
  journal={arXiv preprint arXiv:2506.15759},
  year={2025}
}
```

## Website License
<a rel="license" href="http://creativecommons.org/licenses/by-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-sa/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-sa/4.0/">Creative Commons Attribution-ShareAlike 4.0 International License</a>.
