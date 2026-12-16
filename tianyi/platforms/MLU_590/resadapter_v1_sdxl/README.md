# ResAdapter v1 SDXL on MLU590

ResAdapter lets SDXL generate images at different resolutions. The pipeline
loads both the LoRA and the UNet normalization weights. Inference runs in FP16
on one MLU590. Both platforms use a CPU generator for the initial noise.

## Inference

Run from the repository root. The first run downloads
[SDXL Base 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
from ModelScope and the [ResAdapter weights](https://huggingface.co/jiaxiangc/res-adapter/tree/b690a9798e7a33369e4c6805127df4bb9df19c70/resadapter_v1_sdxl)
from Hugging Face. The [shared configuration](../../../models/resadapter_v1_sdxl/config.json)
uses 512 × 512, 50 Euler steps and guidance 7.5. Both runs omit the negative prompt.

```bash
bash tianyi/platforms/MLU_590/resadapter_v1_sdxl/run.sh \
    --prompt 'a mountain climber in a red jacket' --seed 42 --output /outputs/resadapter_v1_sdxl/climber.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model resadapter_v1_sdxl
```

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141.
The CPU scorer averages accuracy for 80 single-object and 20 two-object
prompts with equal weight per group. Both platforms scored **0.81875**.
