# XLabs FLUX Furry LoRA

This adapter runs on FLUX.1-dev in BF16 with CPU offload on one A100. The archived run used 512 × 512 images, 20 steps, guidance 3.5 and a CUDA noise generator. [Adapter](https://huggingface.co/XLabs-AI/flux-furry-lora/tree/05fe3fdac99b98478a422f06d5c58f109529ed2c)

```sh
bash tianyi/models/xlabs_flux_furry/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/xlabs_flux_furry/bench.png
python3 evaluation/geneval/evaluate.py --model xlabs_flux_furry
```

GenEval accepted 79 of 80 single-object images and 17 of 20 two-object images. The category mean was **0.91875**. [Evaluation](../../../evaluation/geneval)
