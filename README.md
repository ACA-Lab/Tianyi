# Tianyi

Tianyi adapts image, video and 3D generation models for NVIDIA A100, MetaX C500 and Cambricon MLU590. The catalog covers 2,000 models. Each entry links the inference code to its benchmark.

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

On a MetaX C500 host, [build the image and select a GPU](tianyi/platforms/MUXI_C500/README.md#setup). Run the same example with the [C500 launcher](tianyi/platforms/MUXI_C500/quantstack_qwen_image_q6_k/README.md).

```bash
bash tianyi/platforms/MUXI_C500/quantstack_qwen_image_q6_k/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

On a Cambricon MLU590 host, [build the image and select a card](tianyi/platforms/MLU_590/README.md#setup). Run the same example with the [MLU590 launcher](tianyi/platforms/MLU_590/quantstack_qwen_image_q6_k/README.md).

```bash
bash tianyi/platforms/MLU_590/quantstack_qwen_image_q6_k/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

<a href="docs/examples/bench.jpg"><img src="https://cdn.jsdelivr.net/gh/ACA-Lab/Tianyi@main/docs/examples/bench.jpg" width="280" alt="Qwen-Image example of a wooden bench in a park"></a>

### Image editing

Edit the bundled [castle image](docs/examples/castle.jpg) with [FLUX.2 Klein Base 4B](tianyi/models/flux2_klein_base_4b_edit/README.md).

```bash
bash tianyi/models/flux2_klein_base_4b_edit/run.sh \
  --image /workspace/docs/examples/castle.jpg \
  --prompt 'Transfer the image into a hand-sculpted claymation style.' \
  --seed 42 --output /outputs/edited.png
```

<a href="docs/examples/flux-clay.jpg"><img src="https://cdn.jsdelivr.net/gh/ACA-Lab/Tianyi@main/docs/examples/flux-clay.jpg" width="280" alt="FLUX.2 output showing the castle as a hand-sculpted clay scene"></a>

### Image to video

Use the bundled [bear photo](docs/examples/bear.jpg) as the first frame for [LTX-2.3 Distilled](tianyi/models/ltx23_distilled_diffusers_i2v/README.md).

```bash
bash tianyi/models/ltx23_distilled_diffusers_i2v/run.sh \
  --image /workspace/docs/examples/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/clip.mp4
```

The preview comes from the VBench run, which used the benchmark’s own bear photo. [Preview source](docs/examples/README.md)

<a href="docs/examples/ltx-distilled.gif"><img src="https://cdn.jsdelivr.net/gh/ACA-Lab/Tianyi@main/docs/examples/ltx-distilled.gif" width="384" alt="LTX-2.3 output video of a bear holding a fish"></a>

### Multi-view 3D

[VGGT-1B](tianyi/models/vggt_1b/README.md) estimates camera parameters from two bundled views of the same scene.

```bash
bash tianyi/models/vggt_1b/run.sh \
  --images /workspace/docs/examples/kitchen-00.jpg /workspace/docs/examples/kitchen-08.jpg \
  --output /outputs/cameras.npz
```

The plot shows eight cameras estimated by VGGT in an archived CO3D run. [Download the camera parameters](docs/examples/vggt-camera-poses.npz)

<a href="docs/examples/vggt-camera-poses.png"><img src="https://cdn.jsdelivr.net/gh/ACA-Lab/Tianyi@main/docs/examples/vggt-camera-poses.png" width="390" alt="Eight camera poses estimated by VGGT plotted in 3D"></a>

[Image sources and license](docs/examples/README.md)

<a name="evaluation"></a>

## 📊 Evaluation

[Dataset catalog, metric rationale, and reproduction](evaluation/README.md)

Generate and score the 100-prompt [GenEval subset](evaluation/geneval/README.md) with Qwen-Image Q6_K. Results go to `outputs/quantstack_qwen_image_q6_k/geneval100/`.

```bash
python3 evaluation/geneval/evaluate.py --model quantstack_qwen_image_q6_k
```

To rescore the existing images in that directory, add `--score-only`. The [ImgEdit](evaluation/imgedit/README.md), [VBench I2V](evaluation/vbench_i2v/README.md), and [CO3D pose](evaluation/co3d_pose/README.md) guides show how to evaluate the other examples above.

On MetaX C500, evaluate the same 100 prompts with the [C500 GenEval runner](evaluation/geneval/README.md#metax-c500).

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model quantstack_qwen_image_q6_k
```

On Cambricon MLU590, evaluate the same 100 prompts with the [MLU590 GenEval runner](evaluation/geneval/README.md#mlu590).

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model quantstack_qwen_image_q6_k
```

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
[Qualcomm Real-ESRGAN General x4v3](tianyi/models/qai_realesrgan_general_x4v3/README.md)

### 🎬 Video

[Wan2.1 I2V](tianyi/models/wan21_lightx2v_i2v_14b/README.md) ·
[Wan2.2 I2V A14B Q6_K](tianyi/models/wan22_i2v_a14b_q6_k/README.md) ·
[LTX-2.3 Distilled](tianyi/models/ltx23_distilled_diffusers_i2v/README.md) ·
[HunyuanVideo 1.5 I2V 720p Q4_K_S](tianyi/models/hunyuan_video15_720p_i2v_q4_k_s/README.md) ·
[CogVideoX-Fun V1.5 5B InP](tianyi/models/cogvideox_fun_v15_5b_inp/README.md) ·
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

The [A100 catalog](docs/a100/model-catalog.csv) links each archived result to the corresponding model and evaluation entry points.

| Platform | Setup and model examples |
| --- | --- |
| NVIDIA A100 | [Docker images](dockerfiles/README.md) · [Runtime inventory](docs/a100/models.csv) |
| MetaX C500 | [Setup and model launchers](tianyi/platforms/MUXI_C500/README.md) |
| Cambricon MLU590 | [Setup and model launchers](tianyi/platforms/MLU_590/README.md) |

## Contributing

For a new model or device adaptation, include a runnable inference example and the evaluation command for reproducing the result. Follow the [contribution guide](.agent/skills/contribute-code/SKILL.md) and run `pre-commit run --all-files` before submitting.

[License](LICENSE)
