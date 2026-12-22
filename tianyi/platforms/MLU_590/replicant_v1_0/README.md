# Replicant v1.0 on MLU590

[Replicant v1.0](https://huggingface.co/gsdf/Replicant-V1.0) generates images from text using a Stable Diffusion 2.1 checkpoint. The MLU590 runner shares the [checkpoint and sampling settings](../../../models/replicant_v1_0/config.json) with A100. It generates 512 × 512 images in FP16 with 50 PNDM steps and guidance 7.5. Both runners use the full checkpoint and an empty negative prompt.

## Inference

Both platforms generate the initial noise on CPU. Run from the repository root. The first run downloads the checkpoint from Hugging Face and the pipeline configuration from ModelScope.

```bash
bash tianyi/platforms/MLU_590/replicant_v1_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 \
    --output /outputs/replicant_v1_0/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.06875** on MLU590 and **0.06875** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model replicant_v1_0
```
