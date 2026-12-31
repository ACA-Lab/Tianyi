# DreamX-World-5B on Ascend 910B

The first run downloads [DreamX weights](https://huggingface.co/GD-ML/DreamX-World-5B/tree/67487c4a61466bb7166d30b7187dd465e0ac9f6c) and the [Wan2.2 encoder, tokenizer and VAE](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B). The `wk` camera move produces 33 frames at 1280 × 704 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/dreamx_world_5b/run.sh \
    --image /workspace/tianyi/models/dreamx_world_5b/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.819518** on 910B and **0.797556** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model dreamx_world_5b
```
