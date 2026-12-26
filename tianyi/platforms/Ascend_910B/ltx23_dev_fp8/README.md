# LTX-2.3 Dev FP8 on Ascend 910B

The runner downloads the [weights](https://huggingface.co/Lightricks/LTX-2.3-fp8) and generates 121 frames at 960 × 544 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx23_dev_fp8/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_dev_fp8/sample.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx23_dev_fp8
```
