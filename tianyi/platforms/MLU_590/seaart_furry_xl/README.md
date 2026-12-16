# SeaArt Furry XL on MLU590

[SeaArt Furry XL](https://huggingface.co/SeaArtLab/SeaArt-Furry-XL-1.0/tree/e5fbede99f4a7cbd738d337ff9e6c8fa31278741) is an SDXL model for illustrations of anthropomorphic animals. The [A100 configuration](../../../models/seaart_furry_xl/config.json) uses Euler sampling at 512 × 512, 50 steps and guidance 7.5.

## Inference

The first run downloads `furry-xl-4.0.safetensors`, both tokenizers and the SDXL base configuration from Hugging Face. The CPU generates the initial noise from the seed. The MLU runs the denoiser in FP16 and decodes the image in FP32.

```sh
bash tianyi/platforms/MLU_590/seaart_furry_xl/run.sh \
    --prompt 'A fox in a green jacket reading a book' --seed 42 --output /outputs/fox.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141. The CPU scorer matched the A100 scorer on all 100 MLU images, with 55/80 single-object and 8/20 two-object matches. The mean accuracy was **0.54375** on MLU590 and **0.55625** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model seaart_furry_xl
```
