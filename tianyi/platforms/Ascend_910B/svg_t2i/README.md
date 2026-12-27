# SVG-T2I on Ascend 910B

Accept the [Gemma 2 terms](https://huggingface.co/google/gemma-2-2b) and sign in to Hugging Face. The sampler downloads [SVG-T2I](https://huggingface.co/KlingTeam/SVG-T2I), Gemma 2 and [DINOv3](https://huggingface.co/jaychempan/dinov3) on first use.

```bash
bash tianyi/platforms/Ascend_910B/svg_t2i/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
python3 -m evaluation.geneval.evaluate_ascend910b --model svg_t2i
```

With 50 DPM steps, CFG 4 and time shift 10 at 1024 × 1024, both 910B and A100 scored 0.8375 on the first 100 [GenEval prompts](../../../../evaluation/geneval/).
