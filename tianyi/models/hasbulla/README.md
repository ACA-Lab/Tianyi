# Hasbulla

The A100 evaluation uses the author's Diffusers checkpoint with float16 weights and its PNDM scheduler. Each 512 × 512 image is generated in 50 denoising steps with guidance scale 7.5 and a seeded CPU random generator. [Published model](https://huggingface.co/carlosabadia/hasbulla/tree/bcd04b63f2caf1e27e232fdeb86bb5aebef3fe02) · [Configuration](config.json)

Generate one image from the repository root.

```bash
bash tianyi/models/hasbulla/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/hasbulla/sample.png
```

Run the complete 100-image evaluation.

```bash
python3 evaluation/geneval/evaluate.py --model hasbulla
```

The archived GenEval score is **0.71875**. The evaluator accepted 79 of 80 single-object prompts and 9 of 20 two-object prompts. The score is the mean of those two category accuracies. [Evaluation script](../../../evaluation/geneval/evaluate.py)
