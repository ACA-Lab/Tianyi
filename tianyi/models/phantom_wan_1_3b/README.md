# Phantom-Wan 1.3B

The A100 route uses one GPU and generates 81 frames at 832 × 480 and 16 fps. Each VBench input supplies one reference image, resized with the author's aspect-preserving white padding. [Author code](https://github.com/Phantom-video/Phantom/tree/bd84b602dcc949e23c89cbbf266b6f5975f2f025) · [Checkpoints and settings](config.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/phantom_wan_1_3b/run.sh --image /workspace/tianyi/models/phantom_wan_1_3b/bear.jpg \
    --prompt "A brown bear walks through shallow water" --output /outputs/generated.mp4
python3 evaluation/vbench_i2v/evaluate.py --model phantom_wan_1_3b
```

The archived 10-dimension VBench I2V score is **0.825596**.
