# RealVisXL v5.0 Lightning on MLU590

[RealVisXL v5.0 Lightning](https://huggingface.co/SG161222/RealVisXL_V5.0_Lightning/tree/f4454158cedaab9f0688c199561d6c92525f3a85) is an SDXL model for photorealistic images.
It uses five DPM++ SDE steps with Karras sigmas. The [A100 configuration](../../../models/realvis_xl_v5_0_lightning/config.json) sets the output size to 1024 × 1024 and guidance to 1.5.

## Inference

Run from the repository root. The first run downloads the FP16 components from Hugging Face.
The generator draws the initial noise and each SDE noise sample on the MLU.

```sh
bash tianyi/platforms/MLU_590/realvis_xl_v5_0_lightning/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141 and an empty negative prompt.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model realvis_xl_v5_0_lightning
```
