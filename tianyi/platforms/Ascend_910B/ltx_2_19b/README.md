# LTX-2 19B on Ascend 910B

The runner downloads the [weights](https://huggingface.co/Lightricks/LTX-2) and generates 121 frames at 768 × 512 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx_2_19b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_2_19b/sample.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx_2_19b
```
