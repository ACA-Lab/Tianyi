# Hasbulla on MLU590

[Hasbulla](https://huggingface.co/carlosabadia/hasbulla/tree/bcd04b63f2caf1e27e232fdeb86bb5aebef3fe02) generates 512 × 512 images from text. It uses FP16 weights, 50 PNDM steps and guidance 7.5. A CPU generator creates the initial noise for the MLU pipeline.

## Inference

Run from the repository root. The example uses the first GenEval prompt and saves the result to `outputs/hasbulla.png`.

```bash
tianyi/platforms/MLU_590/hasbulla/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/hasbulla.png
```

## Evaluation

The [GenEval subset](../../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141. The two prompt categories carry equal weight.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model hasbulla
```

Both platforms scored 79/80 on single-object prompts and 9/20 on two-object prompts. The category mean was 0.71875.
