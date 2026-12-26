# LTX 2.3 FP8 Quants on Ascend 910B

The runner downloads the [weights](https://huggingface.co/Hippotes/LTX-2.3-quants) and generates 121 frames at 960 × 544 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx23_quants/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_quants/sample.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx23_quants
```
