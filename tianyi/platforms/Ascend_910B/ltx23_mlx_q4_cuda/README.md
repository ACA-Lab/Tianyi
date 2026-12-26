# LTX-2.3 Distilled INT4 on Ascend 910B

The runner downloads the [weights](https://huggingface.co/Hippotes/LTX-2.3-quants) and generates 121 frames at 960 × 544 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx23_mlx_q4_cuda/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_int4.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx23_mlx_q4_cuda
```
