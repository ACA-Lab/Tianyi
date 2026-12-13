# Kandinsky 2.2 Prior on MLU590

The [prior](https://huggingface.co/kandinsky-community/kandinsky-2-2-prior/tree/9fc51ad5732afc5d031724219d22e6c42179c5a8) maps a prompt to a CLIP image embedding.
The [decoder](https://huggingface.co/kandinsky-community/kandinsky-2-2-decoder/tree/9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3) turns that embedding into a 512 × 512 image.
The first run downloads both checkpoints from Hugging Face.

## Inference

Both stages run in FP16 on one MLU590 and share a seeded CPU generator.
The [A100 settings](../../../models/kandinsky_2_2_prior/config.json) use 50 prior steps
at guidance 7.5 and 100 decoder steps at guidance 4.

```bash
bash tianyi/platforms/MLU_590/kandinsky_2_2_prior/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per prompt
for the first 100 prompts, using seeds 42–141. The score averages the accuracies
for 80 single-object and 20 two-object prompts.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model kandinsky_2_2_prior
```

Results are saved in `outputs/kandinsky_2_2_prior/geneval100-mlu590/geneval_metrics.json`.
