# Cosmos

The A100 evaluation uses the author's Diffusers checkpoint with float16 weights and its PNDM scheduler. Each 512 × 512 image is generated in 50 denoising steps with guidance scale 7.5 and a seeded CPU random generator. [Published model](https://huggingface.co/carlosabadia/cosmos/tree/e711d7912a527aef2a41c1daebdd5e28efe41caf) · [Configuration](config.json)

Generate one image from the repository root.

```bash
bash tianyi/models/cosmos/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/cosmos/sample.png
```

Run the complete 100-image evaluation.

```bash
python3 evaluation/geneval/evaluate.py --model cosmos
```

The archived GenEval score is **0.66875**. The evaluator accepted 79 of 80 single-object prompts and 7 of 20 two-object prompts. The score is the mean of those two category accuracies. [Evaluation script](../../../evaluation/geneval/evaluate.py)
