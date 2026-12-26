# Würstchen on MLU590

Würstchen turns a prompt into a compact image embedding, then decodes it with a diffusion model and Paella VQGAN. The first run downloads the [prior](https://huggingface.co/warp-ai/wuerstchen-prior) and [decoder](https://huggingface.co/warp-ai/wuerstchen) pinned in the [A100 configuration](../../../models/wuerstchen/config.json).

Run from the repository root. Both stages use FP16 on one MLU590. A single CPU generator supplies the noise for each prompt. The prior runs 60 steps at guidance 4, followed by 50 decoder steps at guidance 7.5 for a 512 × 512 image.

```bash
bash tianyi/platforms/MLU_590/wuerstchen/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/wuerstchen/bench.png
```

## GenEval

The [GenEval evaluator](../../../../evaluation/geneval/README.md) generates and scores the same 100 prompts and seeds as A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model wuerstchen
```
