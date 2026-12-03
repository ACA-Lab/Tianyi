# Evo-Ukiyoe v1

The loader merges four SDXL denoisers with Sakana AI's coefficients, uses the Japanese CLIP encoder, and fuses the Evo-Ukiyoe LoRA at scale 1. The FP16 A100 run generated 1024 × 1024 images with 40 Euler steps, guidance 8, and a CPU generator. Set `HF_TOKEN` for an account with access to Japanese Stable Diffusion XL. [Author's merge recipe](https://huggingface.co/SakanaAI/Evo-Ukiyoe-v1/blob/331334304c404ed2bc09f4cf249cd86d4133b5e3/evo_ukiyoe_v1.py)

```sh
bash tianyi/models/evo_ukiyoe/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/evo_ukiyoe/bench.png
python3 evaluation/geneval/evaluate.py --model evo_ukiyoe
```

GenEval accepted 73 of 80 single-object images and 6 of 20 two-object images. Mean category accuracy was **0.60625**. [GenEval protocol](../../../evaluation/geneval/README.md)
