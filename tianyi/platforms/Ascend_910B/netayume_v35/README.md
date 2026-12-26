# NetaYume v3.5 Pretrained on Ascend 910B

The runner downloads the [weights](https://huggingface.co/duongve/NetaYume-Lumina-Image-2.0) and generates a 1024 × 1024 image in 40 steps.

```bash
bash tianyi/platforms/Ascend_910B/netayume_v35/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/netayume_v35/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model netayume_v35
```
