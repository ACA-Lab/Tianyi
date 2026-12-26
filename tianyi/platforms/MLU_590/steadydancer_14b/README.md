# SteadyDancer 14B on MLU590

[SteadyDancer](https://github.com/MCG-NJU/SteadyDancer) animates a reference image from two aligned pose sequences. One MLU590 runs the denoiser and VAE. The CPU computes the CLIP image features and double-precision rotary embeddings. The model moves idle weights to host memory between stages.

## Inference

The first run downloads [SteadyDancer](https://huggingface.co/MCG-NJU/SteadyDancer-14B) and [Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P) components from Hugging Face. The shared `HF_HOME` needs the A100 math tables. For an empty cache, run these commands once on an A100 with CUDA 12.4.

```bash
python3 -m scripts.build_mlu590_sincos
python3 tianyi/platforms/MLU_590/wan13b_causvid_musubi/tables.py
python3 tianyi/platforms/MLU_590/kohaku_xl_epsilon/tables.py
```

Use the [A100 manifest](../../../models/steadydancer_14b/README.md) format. Each pose directory contains `0000.jpg` through `0080.jpg`.

Example inputs · [sample-poses.json](../../../models/steadydancer_14b/sample-poses.json) · [full-person.jpg](../../../models/steadydancer_14b/full-person.jpg) · [pose-jpg](../../../models/steadydancer_14b/pose-jpg/) · [pose-negative](../../../models/steadydancer_14b/pose-negative/)

```bash
bash tianyi/platforms/MLU_590/steadydancer_14b/run.sh \
  /workspace/tianyi/models/steadydancer_14b/sample-poses.json
```

An 832 × 480 input produces 81 frames at 832 × 464 and 16 fps. The sampler uses 40 UniPC steps, shift 3, text guidance 5 and pose guidance 1.

## DAVIS-2017

```bash
python3 evaluation/steadydancer_davis/evaluate_MLU590.py --model steadydancer_14b
```

The [DAVIS evaluator](../../../../evaluation/steadydancer_davis/) downloads the validation split and DWPose weights, prepares three clips and generates videos with seeds 42–44. It scores every fifth frame and writes PCK@0.10 to `outputs/steadydancer_14b/davis-mlu590/pose_pck.json`.
