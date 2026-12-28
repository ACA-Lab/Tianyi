# SEINE on Ascend 910B

The runner downloads [SEINE](https://huggingface.co/Vchitect/SEINE) and [Stable Diffusion 1.4](https://huggingface.co/CompVis/stable-diffusion-v1-4). It uses the input image as the first frame of a 16-frame clip at 560 × 240 and 8 fps.

```bash
tianyi/platforms/Ascend_910B/seine/run.sh --image /workspace/tianyi/models/seine/bear.jpg \
    --prompt "A bear walks through shallow water" --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model seine
```

Across 15 clips, the mean over 10 [VBench I2V dimensions](../../../../evaluation/vbench_i2v/) was **0.725408** on 910B and **0.763497** on A100.
