# Open-Sora v2 on Ascend 910B

[Open-Sora v2](https://huggingface.co/hpcai-tech/Open-Sora-v2) generates a reference image with FLUX, then animates it into 129 frames at 336 × 192 and 24 fps. The two stages share one card and run T5 on the CPU.

```sh
tianyi/platforms/Ascend_910B/opensora_v2/run.sh \
  --prompt "Rain falling gently on the ocean" --seed 42 --output /outputs/opensora-v2.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model opensora_v2
```

The 15 [VBench T2V](../../../../evaluation/vbench_t2v/) prompts scored **0.710864** across 16 dimensions (A100 **0.719022**).
