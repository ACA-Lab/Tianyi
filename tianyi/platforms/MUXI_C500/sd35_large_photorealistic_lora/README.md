# SD3.5 Large Photorealistic LoRA on MetaX C500

[Photorealistic LoRA](https://huggingface.co/prithivMLmods/SD3.5-Large-Photorealistic-LoRA)
adapts Stable Diffusion 3.5 Large for photographic images. The loader maps
the original joint blocks to Diffusers layers and fuses the LoRA at scale 1.
The [author's example](https://huggingface.co/prithivMLmods/SD3.5-Large-Photorealistic-LoRA#setting-up)
uses BF16, 960 × 1280 pixels, 24 steps and guidance 4.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root. The launcher downloads the
[base model](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-3.5-large)
from ModelScope and the adapter from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/sd35_large_photorealistic_lora/run.sh \
    --prompt "photorealistic photography of a stone bench in a garden" \
    --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The CPU evaluator scores one image per prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_large_photorealistic_lora
```

For an [A100 comparison](../../../../evaluation/geneval/MUXI_C500.md#matching-c500-sampling-on-a100), use the same
entry point to fuse the LoRA and keep the 24-step settings.
