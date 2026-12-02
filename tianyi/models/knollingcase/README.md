# Knollingcase

The A100 evaluation uses the author's Diffusers checkpoint with float16 weights and its PNDM scheduler. Each 512 × 512 image is generated in 50 denoising steps with guidance scale 7.5 and a seeded CPU random generator. [Published model](https://huggingface.co/Aybeeceedee/knollingcase/tree/4b09f89753c1dcf0fbe1d47d53b68a54388a9bc0) · [Configuration](config.json)

Generate one image from the repository root.

```bash
bash tianyi/models/knollingcase/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/knollingcase/sample.png
```

Run the complete 100-image evaluation.

```bash
python3 evaluation/geneval/evaluate.py --model knollingcase
```

The archived GenEval score is **0.73125**. The evaluator accepted 77 of 80 single-object prompts and 10 of 20 two-object prompts. The score is the mean of those two category accuracies. [Evaluation script](../../../evaluation/geneval/evaluate.py)
