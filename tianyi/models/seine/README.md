# SEINE

SEINE uses one A100 per clip. The archived run used the author's first-frame mask, 250 DDPM steps and FP16 to generate 16 frames at 560 × 240 and 8 fps. [Author code](https://github.com/Vchitect/SEINE/tree/bd8d519ef4e7ce761f0b1064f906bb96f4cd3ebe) · [Checkpoints and settings](config.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/seine/run.sh --image /workspace/tianyi/models/seine/bear.jpg \
    --prompt "A bear walks through shallow water" --output /outputs/generated.mp4
python3 evaluation/vbench_i2v/evaluate.py --model seine
```

The archived 10-dimension VBench I2V score is **0.763497** across the 15 frozen clips.
