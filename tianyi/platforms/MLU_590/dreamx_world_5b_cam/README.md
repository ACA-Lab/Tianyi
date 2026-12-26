# DreamX-World-5B-Cam on MLU590

[DreamX-World-5B-Cam](https://huggingface.co/GD-ML/DreamX-World-5B-Cam/tree/a4379c7723f6ebd02139e2e8fd62d6ef523e86e3) turns an image and a prompt into a video with a specified camera path. The [shared configuration](../../../models/dreamx_world_5b_cam/config.json) selects the author's `wk` camera action at speed 6, 20 FlowMatch steps and guidance 3.0.

## Inference

The first run downloads the transformer from Hugging Face and the Wan 2.2 text encoder, tokenizer and VAE from ModelScope. The [ProPE pipeline](https://github.com/AMAP-ML/DreamX-World/tree/a1f4c6e5e45600718e5236955f2e0702e53fc275) runs on one MLU590 in BF16. The CPU handles the double-precision position calculations. The output contains 33 frames at 640 × 352 and 16 fps.

Example input · [source.jpg](../../../models/dreamx_world_5b_cam/source.jpg)

```bash
bash tianyi/platforms/MLU_590/dreamx_world_5b_cam/run.sh \
  --image /workspace/tianyi/models/dreamx_world_5b_cam/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/dreamx-cam.mp4
```

## Evaluation

The [VBench I2V runner](../../../../evaluation/vbench_i2v/README.md) generates 15 clips with seeds 42–56 and averages the ten dimension scores. The MLU590 run scored **0.741924** against **0.779159** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model dreamx_world_5b_cam
```
