# MMD V1-18 Model Merge Alpha on MetaX C500

[MMD V1-18 Model Merge Alpha](https://huggingface.co/ShinCore/MMDv1-18)
generates images from text using Stable Diffusion 1.5. The first run fetches
the checkpoint from Hugging Face and the [pipeline configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
from ModelScope.

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The launcher enables the A100 random stream. Both platforms use the same
[sampling settings](../../../models/mmd_v1_18_alpha/config.json) for FP32
inference at 512 × 512 with 30 DPM++ steps with Karras sigmas and guidance 7.
Both use CLIP skip 1 and the same negative prompt.

```bash
tianyi/platforms/MUXI_C500/mmd_v1_18_alpha/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/mmd_v1_18_alpha/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image for
each of the first 100 prompts with seeds 42–141 and scores them on the CPU.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mmd_v1_18_alpha
```
