# Super Cereal SDXL on MLU590

Super Cereal is an SDXL LoRA for cereal box illustrations. The adapter runs unfused on the pinned SDXL base in FP16. GenEval uses 512 × 512 images, 50 Euler steps, guidance 7.5 and CPU seeds. [LoRA](https://huggingface.co/ostris/super-cereal-sdxl-lora/tree/89e228d4c5aec115d3db467640570558a94f0b48)

## Inference

```sh
tianyi/platforms/MLU_590/super_cereal_sdxl/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model super_cereal_sdxl
```
