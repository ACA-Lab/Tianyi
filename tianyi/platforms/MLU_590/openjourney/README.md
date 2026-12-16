# Openjourney on MLU590

Openjourney is a Stable Diffusion fine-tune for stylized images. The pipeline
loads the [published components](https://huggingface.co/prompthero/openjourney/tree/f4572661b028c732b2b97c8fbdc32fa5db3afe03)
in FP32, then converts them to FP16, including the safety checker.

## Inference

Run from the repository root. The first run downloads the weights from Hugging Face.
The [A100 settings](../../../models/openjourney/config.json) use 50 PNDM steps,
guidance 7.5 and an empty negative prompt at 512 × 512. The MLU run reconstructs
the initial noise from the seed using a Philox approximation.

```bash
bash tianyi/platforms/MLU_590/openjourney/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/openjourney/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model openjourney
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds
42–141 and scores them on CPU. Both platforms got 79/80 single-object prompts
and 5/20 two-object prompts correct, for a mean accuracy of **0.61875**.
