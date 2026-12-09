# Tianyi

Tianyi is an open-source project to adapt more than 2,000 AI models to different GPU platforms and verify that the ports meet their model quality targets. We adapt inference runtimes and operators for NVIDIA A100, MetaX C500, and Cambricon MLU590, package the dependencies in Docker, and evaluate outputs using documented datasets, settings, and metrics.

Developers can build on the device-specific code and reproduce the benchmarks to verify model quality before deployment. The A100 catalog records the published scores. The C500 and MLU590 branches document their available ports and evaluation results.

[Quick Start](#quick-start) · [Evaluation](#evaluation) · [Supported Models](#supported-model-ecosystem) · [Contributing](#contributing)

<a name="quick-start"></a>

## 🚀 Quick Start

Run these examples from the repository root on an NVIDIA A100 host with GPU-enabled Docker and Python 3. [Sign in to GHCR](dockerfiles/README.md) before the first pull. The launchers select the runtime image and reuse the Hugging Face cache for model weights.

```bash
git clone https://github.com/ACA-Lab/Tianyi.git
cd Tianyi
export GPU_ID=0
mkdir -p outputs
```

The container's `/outputs` directory maps to `outputs/` in the checkout.

### Text to image

Generate a park bench with [Qwen-Image Q6_K](tianyi/models/quantstack_qwen_image_q6_k/README.md).

```bash
bash tianyi/models/quantstack_qwen_image_q6_k/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

<img src="docs/examples/bench.jpg" width="280" alt="Qwen-Image example of a wooden bench in a park">

### Image editing

Edit the bundled [castle image](docs/examples/castle.jpg) with [FLUX.2 Klein Base 4B](tianyi/models/flux2_klein_base_4b_edit/README.md).

```bash
bash tianyi/models/flux2_klein_base_4b_edit/run.sh \
  --image /workspace/docs/examples/castle.jpg \
  --prompt 'Transfer the image into a hand-sculpted claymation style.' \
  --seed 42 --output /outputs/edited.png
```

<img src="docs/examples/flux-clay.jpg" width="280" alt="FLUX.2 output showing the castle as a hand-sculpted clay scene">

### Image to video

Use the bundled [bear photo](docs/examples/bear.jpg) as the first frame for [LTX-2.3 Distilled](tianyi/models/ltx23_distilled_diffusers_i2v/README.md).

```bash
bash tianyi/models/ltx23_distilled_diffusers_i2v/run.sh \
  --image /workspace/docs/examples/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/clip.mp4
```

The preview comes from the VBench run, which used the benchmark’s own bear photo. [Preview source](docs/examples/README.md)

<img src="docs/examples/ltx-distilled.gif" width="384" alt="LTX-2.3 output video of a bear holding a fish">

### Multi-view 3D

[VGGT-1B](tianyi/models/vggt_1b/README.md) estimates camera parameters from two bundled views of the same scene.

```bash
bash tianyi/models/vggt_1b/run.sh \
  --images /workspace/docs/examples/kitchen-00.jpg /workspace/docs/examples/kitchen-08.jpg \
  --output /outputs/cameras.npz
```

The plot shows eight cameras estimated by VGGT in an archived CO3D run. [Download the camera parameters](docs/examples/vggt-camera-poses.npz)

<img src="docs/examples/vggt-camera-poses.png" width="390" alt="Eight camera poses estimated by VGGT plotted in 3D">

[Image sources and license](docs/examples/README.md)

<a name="evaluation"></a>

## 📊 Evaluation

[Dataset catalog, metric rationale, and reproduction](evaluation/README.md)

Generate and score the 100-prompt [GenEval subset](evaluation/geneval/README.md) with Qwen-Image Q6_K. Results go to `outputs/quantstack_qwen_image_q6_k/geneval100/`.

```bash
python3 evaluation/geneval/evaluate.py --model quantstack_qwen_image_q6_k
```

To rescore the existing images in that directory, add `--score-only`. The [ImgEdit](evaluation/imgedit/README.md), [VBench I2V](evaluation/vbench_i2v/README.md), and [CO3D pose](evaluation/co3d_pose/README.md) guides show how to evaluate the other examples above.

<a name="supported-model-ecosystem"></a>

## 🧩 Supported Model Ecosystem

### 🎨 Image

[Qwen-Image Q6_K](tianyi/models/quantstack_qwen_image_q6_k/README.md) ·
[Qwen-Image-Edit-2511 FP8](tianyi/models/qwen_image_edit_2511_fp8/README.md) ·
[FLUX.2 Klein Base 4B](tianyi/models/flux2_klein_base_4b_edit/README.md) ·
[Stable Diffusion 3.5 Large](tianyi/models/stable_diffusion_3_5_large/README.md) ·
[HiDream-I1-Dev](tianyi/models/hidream_i1_dev/README.md) ·
[Z-Image Turbo](tianyi/models/z_image_turbo/README.md) ·
[InstructIR](tianyi/models/instructir/README.md) ·
[Real-ESRGAN General x4v3](tianyi/models/realesrgan_general_x4v3_pytorch/README.md)

### 🎬 Video

[Wan2.1 I2V](tianyi/models/wan21_lightx2v_i2v_14b/README.md) ·
[Wan2.2 I2V INT8](tianyi/models/wan22_i2v_int8_w8a8/README.md) ·
[LTX-2.3 Distilled](tianyi/models/ltx23_distilled_diffusers_i2v/README.md) ·
[HunyuanVideo 1.5 I2V](tianyi/models/hunyuan_video15_720p_i2v/README.md) ·
[CogVideoX-Fun 5B InP](tianyi/models/cogvideox_fun_5b_inp/README.md) ·
[AnimateDiff-Lightning](tianyi/models/animatediff_lightning_8step/README.md) ·
[VACE Wan2.1](tianyi/models/vace_wan21_1_3b_preview/README.md) ·
[SeedVR2 7B](tianyi/models/seedvr2_7b/README.md)

### 🧊 3D

[TRELLIS.2-4B](tianyi/models/trellis2_4b/README.md) ·
[Hunyuan3D-2 Shape](tianyi/models/hunyuan3d_2_shape/README.md) ·
[3DTopia-XL](tianyi/models/threedtopia_xl/README.md) ·
[Stable Fast 3D](tianyi/models/stable_fast_3d/README.md) ·
[TripoSR](tianyi/models/triposr/README.md) ·
[VGGT-1B](tianyi/models/vggt_1b/README.md) ·
[MVSplat](tianyi/models/mvsplat/README.md)

Find the inference and evaluation entry points, benchmark protocols, and archived scores in the [full A100 model catalog](docs/a100/model-catalog.csv).

| Platform | Setup and model examples |
| --- | --- |
| NVIDIA A100 | [Docker images](dockerfiles/README.md) · [Runtime inventory](docs/a100/models.csv) |
| MetaX C500 | [MUXI_C500 branch](https://github.com/ACA-Lab/Tianyi/tree/MUXI_C500) |
| Cambricon MLU590 | [MLU_590 branch](https://github.com/ACA-Lab/Tianyi/tree/MLU_590) |

## Contributing

For a new model or device adaptation, include a runnable inference example and the evaluation command for reproducing the result. Follow the [contribution guide](.agent/skills/contribute-code/SKILL.md) and run `pre-commit run --all-files` before submitting.

[License](LICENSE)
