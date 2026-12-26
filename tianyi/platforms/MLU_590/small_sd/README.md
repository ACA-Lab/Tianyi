# Small-SD on MLU590

[Small-SD](https://huggingface.co/segmind/small-sd/tree/f8b087e68071a29bbe85a4b07e6e1e8998d59aa7) is a smaller Stable Diffusion 1.4 model with a pruned UNet. The launcher downloads the Small-SD components from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/small_sd/config.json) use multistep DEIS with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/small_sd/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/small_sd/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.73750** on MLU590 and **0.73750** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model small_sd
```
