# LTX 2.3 90s Animation on Ascend 910B

The runner downloads the [style LoRA](https://huggingface.co/vrgamedevgirl84/LTX_2.3_90s_Animation_Style_LoRa) and [base weights](../../../models/ltx23_90s_animation/config.json). It generates 17 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx23_90s_animation/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_90s_animation/sample.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions on CPU.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx23_90s_animation
```
