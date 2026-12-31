# LingBot World V2 14B Q6_K ComfyUI on Ascend 910B

The launcher downloads the [Q6_K denoiser, UMT5 encoder and Wan VAE](https://huggingface.co/realrebelai/LingBot_World_V2_ComfyUI/tree/79be5d5f30d63327ac6020ced7f653cdbc301f49). The camera moves forward and then stops. Each clip has 21 frames at 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/lingbot_world_v2_comfy/run.sh \
    --image /workspace/tianyi/models/lingbot_world_v2_comfy/source.jpg \
    --prompt 'A brown bear in the water with a fish in its mouth.' \
    --seed 42 --output /outputs/lingbot-world.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.840524** on 910B and **0.840423** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model lingbot_world_v2_comfy
```
