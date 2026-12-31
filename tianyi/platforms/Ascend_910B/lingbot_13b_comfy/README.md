# LingBot 1.3B ComfyUI on Ascend 910B

The launcher downloads the [LingBot weights](https://huggingface.co/realrebelai/LingBot_ComfyUI/tree/65ede0df6bf6f7800aa74622b5048c769298d966). The experimental image-to-video workflow generates 41 frames at 832 × 480 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/lingbot_13b_comfy/run.sh \
    --image /workspace/tianyi/models/lingbot_13b_comfy/source.jpg \
    --prompt 'A brown bear in the water with a fish in its mouth.' \
    --seed 42 --output /outputs/lingbot.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.839190** on 910B and **0.857596** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model lingbot_13b_comfy
```
