# SVG-T2I

Kling’s stage-four T274M model runs on one A100 in BF16. The archived run used 1024 × 1024 images, 50 DPM steps, time shift 10 and CFG 4. The author sampler’s `--ema` flag leaves the loaded checkpoint at `consolidated.00-of-01.pth`. [Checkpoint](https://huggingface.co/KlingTeam/SVG-T2I/tree/5ed7d0d575dc4368bbc60abe361591a252ef493b) · [Author sampler](https://github.com/KlingTeam/SVG-T2I/tree/03f14b61c82c6e9bbde6d27878aeac5504a234f3)

Accept the [Gemma 2 access terms](https://huggingface.co/google/gemma-2-2b) and authenticate with Hugging Face before running.

```sh
bash tianyi/models/svg_t2i/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Run `M001022-t2i-02` accepted 74/80 single-object and 15/20 two-object images for a GenEval100 score of **0.8375**. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model svg_t2i
```
