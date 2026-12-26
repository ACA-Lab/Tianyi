# LTX 2.3 CRT Animation on Ascend 910B

The runner downloads the [weights](https://huggingface.co/lovis93/crt-animation-terminal-ltx-2.3-lora) and generates 33 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx23_crt_animation/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_crt_animation/sample.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx23_crt_animation
```
