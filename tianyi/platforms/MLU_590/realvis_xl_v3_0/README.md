# RealVisXL v3.0 on MLU590

[RealVisXL v3.0](https://huggingface.co/SG161222/RealVisXL_V3.0/tree/5dd66d6fe796ff7b5a31595e5d0ac2f6a39e7ad9) is an SDXL checkpoint for photorealistic images. The launcher downloads the model and the SDXL base configuration from Hugging Face. It runs in FP32 at 1024 × 1024 with 25 DPM++ SDE Karras steps, guidance 7 and the model card’s negative prompt.

## Inference

```sh
bash tianyi/platforms/MLU_590/realvis_xl_v3_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/) uses 100 prompts and seeds 42–141. Each seed controls both the initial noise and the Brownian noise on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model realvis_xl_v3_0
```
