# Hi3D

Generate a 16-frame orbit of an object on one A100. U2NET removes the background on CPU. The model generates a 512 × 512 orbit, then refines it at 1024 × 1024. Both stages use the author's 25-step Euler EDM sampler. [Author source](https://github.com/yanghb22-fdu/Hi3D-Official/tree/aeb275b084c17c8f8ab30a4bc17e9ebc703fa83e) · [Checkpoints](https://huggingface.co/hbyang/Hi3D/tree/612f0bee1f12dfc376b23f62748a88378356fd82)

Example input · [mug.png](mug.png)

```bash
bash scripts/run_a100.sh a100-cu124-hi3d python -m tianyi.models.hi3d.infer \
    --image /workspace/tianyi/models/hi3d/mug.png --elevation 5 --seed 42 --output-dir /outputs/hi3d
```

The two stages write `first.mp4` and `second.mp4` at 8 fps. [GSO evaluation](../../../evaluation/hi3d_gso/README.md)
