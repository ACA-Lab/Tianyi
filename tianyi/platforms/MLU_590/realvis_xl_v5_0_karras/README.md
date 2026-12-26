# RealVisXL v5.0 on MLU590

RealVisXL v5.0 is an SDXL model for photorealistic images.
This preset uses the [author's negative prompt and DPM++ 2M Karras sampler](https://huggingface.co/SG161222/RealVisXL_V5.0/blob/ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc/README.md#L11-L16).
Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

## Inference

Run from the repository root. The first run downloads the FP16 components
from Hugging Face. The [shared configuration](../../../models/realvis_xl_v5_0_karras/config.json) sets the image size
to 1024 × 1024, the step count to 50 and the guidance scale to 7.

```sh
bash tianyi/platforms/MLU_590/realvis_xl_v5_0_karras/run.sh --prompt 'a red bicycle' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 prompts.
Both platforms draw the initial noise on CPU with seeds 42–594.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model realvis_xl_v5_0_karras --full
```
