# Phantom-Wan 1.3B on MLU590

Phantom-Wan generates a video from a text prompt and a reference image of the subject. The A100 and MLU590 entries share the same checkpoint, reference resizing, and 50-step UniPC settings. Each clip has 81 frames at 832 × 480 and 16 fps. On MLU590, attention processes 4,096 query tokens at a time and keeps the full key and value sequences. [Author code](https://github.com/Phantom-video/Phantom/tree/bd84b602dcc949e23c89cbbf266b6f5975f2f025) · [Checkpoints and settings](../../../models/phantom_wan_1_3b/config.json)

The runner uses the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) and downloads the pinned weights from Hugging Face.

Example input · [bear.jpg](../../../models/phantom_wan_1_3b/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/phantom_wan_1_3b/run.sh \
  --image /workspace/tianyi/models/phantom_wan_1_3b/bear.jpg \
  --prompt 'A brown bear walks through shallow water' \
  --output /outputs/phantom.mp4
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md) generates 15 clips on MLU590 and scores them with the archived ten-dimension CPU protocol. The paired archive scores are **0.805207** on MLU590 and **0.825596** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model phantom_wan_1_3b
```
