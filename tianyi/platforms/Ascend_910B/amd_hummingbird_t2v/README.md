# AMD Hummingbird on Ascend 910B

The first run downloads the [merged 0.9B checkpoint](https://huggingface.co/amd/AMD-Hummingbird-T2V). Eight T2V-Turbo steps produce 26 frames at 512 × 320 and 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/amd_hummingbird_t2v/run.sh \
  --prompt 'A sailboat crosses a lake at sunrise' --seed 42 --output /outputs/sailboat.mp4
```

Evaluate the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) with seeds 42–56.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model amd_hummingbird_t2v
```
