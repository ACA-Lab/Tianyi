# VideoCrafter2 on Ascend 910B

The first run downloads [VideoCrafter2](https://huggingface.co/VideoCrafter/VideoCrafter2). Each clip has 16 frames at 512 × 320 and 10 fps.

```bash
bash tianyi/platforms/Ascend_910B/videocrafter2/run.sh \
  --prompt 'A heron takes off over the water' --seed 42 --output /outputs/heron.mp4
```

Evaluate the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) with seeds 42–56.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model videocrafter2
```
