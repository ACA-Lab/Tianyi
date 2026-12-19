# Japanese Stable Diffusion XL on MLU590

[Japanese SDXL](https://huggingface.co/stabilityai/japanese-stable-diffusion-xl) generates images from Japanese or English prompts. Accept the model license and sign in to Hugging Face before the first run. The [A100 loader](../../../models/japanese_stable_diffusion_xl/infer.py) downloads the author's pipeline, tokenizer and FP16 weights.

## Inference

The model generates 512 × 512 images using 50 PNDM steps and guidance 7.5. Both platforms draw the initial noise on CPU and decode in FP32. On MLU590, 16 UNet convolutions accumulate in FP32 and GroupNorm rounds its statistics to FP16.

```sh
bash tianyi/platforms/MLU_590/japanese_stable_diffusion_xl/run.sh \
  --prompt "ベンチの写真" --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the same 100 English [GenEval](../../../../evaluation/geneval/README.md) prompts and seeds 42–141 as on A100. The CPU detector scores 80 single objects and 20 pairs. Each category contributes half of the final score.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model japanese_stable_diffusion_xl
```
