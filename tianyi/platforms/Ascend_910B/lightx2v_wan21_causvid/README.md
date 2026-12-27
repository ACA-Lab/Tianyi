# LightX2V Wan2.1 CausVid on Ascend 910B

The runner downloads the [14B checkpoint](https://huggingface.co/lightx2v/Wan2.1-T2V-14B-CausVid) and joins three overlapping fragments into a 225-frame video at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/lightx2v_wan21_causvid/run.sh --prompt 'A swimmer crosses a quiet bay.' --seed 42 --output /outputs/bay.mp4
```

The 15 [VBench prompts](../../../../evaluation/vbench_t2v/) scored 0.6618 on 910B and 0.6726 on A100 across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model lightx2v_wan21_causvid
```
