# Yuzu Lemon Chai Latte v9.5 on MLU590

[Yuzu Lemon Chai Latte v9.5](https://huggingface.co/thiros/YuzuLemonTea/blob/77a62ead3dc9cc4ce2eba10452c22b89b9ec7e2d/YuzuLemonChaiLatte_v9.5-pruned.safetensors) is a Stable Diffusion 1.5 text-to-image checkpoint. The first run downloads the pruned v9.5 file and the SD 1.5 pipeline configuration from Hugging Face. The text encoder and UNet use FP16, and the VAE decodes in FP32 on MLU590.

## Inference

Run from the repository root. The [A100 configuration](../../../models/yuzu_lemon_chai_latte_v9_5/config.json) sets the image size to 512 × 512, with 50 PNDM steps, guidance 7.5 and an empty negative prompt.

```sh
bash tianyi/platforms/MLU_590/yuzu_lemon_chai_latte_v9_5/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model yuzu_lemon_chai_latte_v9_5
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images using a CPU random generator with seeds 42–141. The CPU detector marked 77/80 single-object and 9/20 two-object prompts correct on MLU590. Mean category accuracy was **0.70625** on MLU590 and **0.68750** on A100.
