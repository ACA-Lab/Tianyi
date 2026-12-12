# RealVisXL v3.0 on MetaX C500

RealVisXL v3.0 is a Stable Diffusion XL model for photorealistic images.
It loads the [A100 checkpoint](../../../models/realvis_xl_v3_0/config.json)
in FP32 and generates 1024 × 1024 images at guidance 7. The
[model card](https://huggingface.co/SG161222/RealVisXL_V3.0/blob/5dd66d6fe796ff7b5a31595e5d0ac2f6a39e7ad9/README.md)
recommends DPM++ SDE Karras and 15–30 steps. This entry uses 25 steps and
the recommended negative prompt.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated render node. The shared C500 image
downloads the pinned Hugging Face files on first use.

```sh
bash tianyi/platforms/MUXI_C500/realvis_xl_v3_0/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/realvis_xl_v3_0/bench.png
```

For the A100 comparison, use the current [A100 image](../../../../dockerfiles/Dockerfile_a100_cu124)
with TorchSDE and run the same module. The default A100 launcher selects
Euler ancestral sampling.

```sh
bash scripts/run_a100.sh a100-cu124-py310 env PYTHONPATH=/opt/tianyi/k-diffusion \
  python3 -m tianyi.platforms.MUXI_C500.realvis_xl_v3_0.infer \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/realvis_xl_v3_0/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. Each seed controls both the initial noise and the Brownian
noise on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realvis_xl_v3_0
```
