# El Risitas on MLU590

[El Risitas](https://huggingface.co/Fictiverse/ElRisitas/tree/8f6cd5561f256004f016445e41199b6e7b57332c) is a Stable Diffusion model for portraits of the Spanish comedian El Risitas. The launcher uses the Diffusers weights from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/el_risitas/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/el_risitas/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/el_risitas/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.55625** on MLU590 and **0.55625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model el_risitas
```
