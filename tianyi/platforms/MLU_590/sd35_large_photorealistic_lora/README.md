# SD3.5 Large Photorealistic LoRA on MLU590

This adapter tunes Stable Diffusion 3.5 Large for photorealistic text-to-image generation. The MLU590 pipeline fuses the adapter at scale 1.0 and keeps the T5 normalization output in the weight dtype. It generates 1024 × 1024 images with 28 FlowMatch Euler steps and guidance 4.5. [Base checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-3.5-large) · [Adapter](https://huggingface.co/prithivMLmods/SD3.5-Large-Photorealistic-LoRA/tree/cc0210577df3904ec259d757cfd4ac2a8b158311)

## Inference

The shared image downloads the base from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/sd35_large_photorealistic_lora/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/sd35_large_photorealistic_lora/bench.png
```

## Evaluation

GenEval generates images for the first 100 prompts on MLU590 and scores them on CPU. The archived run scored **0.925**, with 80/80 single-object and 17/20 two-object images correct.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sd35_large_photorealistic_lora
```
