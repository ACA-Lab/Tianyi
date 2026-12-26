# Wan2.2-Fun-5B-Control on MLU590

Wan2.2-Fun-5B-Control uses the reference image for appearance and the author’s pose video for motion. It generates 121 frames at 704 × 1280 and 24 fps with BF16, 40 flow-matching steps, guidance 6 and TeaCache. The model runs on one MLU590 with sequential weight offload. The first run downloads the pinned checkpoint from Hugging Face. [Model release](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control/tree/b8bc1a65ab71d054ba4636dc0dac104aa4df2686) · [Sampling settings](../../../models/wan22_fun_5b_control/config.json)

Example input · [bear.jpg](../../../models/wan22_fun_5b_control/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/wan22_fun_5b_control/run.sh \
  --image /workspace/tianyi/models/wan22_fun_5b_control/bear.jpg \
  --prompt 'a brown bear in the water' \
  --seed 42 --output /outputs/wan22_fun_5b_control/sample.mp4
```

VBench I2V downloads the 15 official condition images, generates clips on MLU590 and scores them on CPU. The archived mean across 10 dimensions was **0.867985** on MLU590 and **0.829293** on A100. [Evaluation protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_fun_5b_control
```
