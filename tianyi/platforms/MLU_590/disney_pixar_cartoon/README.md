# Disney Pixar Cartoon on MLU590

[Disney Pixar Cartoon](https://huggingface.co/stablediffusionapi/disney-pixar-cartoon/tree/f1c0c890f17b66ac9c5d16c3024a22a532d44d40) is a Stable Diffusion checkpoint for cartoon-style illustrations. The launcher downloads the Diffusers weights from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/disney_pixar_cartoon/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/disney_pixar_cartoon/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/disney_pixar_cartoon/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.61250** on MLU590 and **0.58750** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model disney_pixar_cartoon
```
