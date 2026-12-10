# SkyReels V1 Hunyuan I2V

The two-A100 run uses the author’s image conditioning, CFG parallelism and parameter-level CPU offload. It samples 49 frames at 640 × 384 in 15 steps. Each frozen prompt carries the `FPS-24, ` prefix. The output frame rate is 24 fps. [Checkpoint](https://huggingface.co/Skywork/SkyReels-V1-Hunyuan-I2V/tree/6d876225d6d508acfbc456695886a730ac0ddd4f) · [Author code](https://github.com/SkyworkAI/SkyReels-V1/tree/cb0ceaa2bef25772ba3096d740922f596b660c17) · [Component revisions and parameters](config.json)

Example input · [reference.jpg](reference.jpg)

```sh
GPU_ID=0,1 bash tianyi/models/skyreels_v1_hunyuan_i2v/run.sh --image /workspace/tianyi/models/skyreels_v1_hunyuan_i2v/reference.jpg --prompt "A brown bear in the water with a fish in its mouth." --seed 42 --output /outputs/skyreels_v1_hunyuan_i2v.mp4
```

Run `M001881-vbench-i2v15-20261130` scored all 15 videos. The mean over the 10 VBench dimensions was **0.8828239149960189**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
GPU_ID=0,1 python3 evaluation/vbench_i2v/evaluate.py --model skyreels_v1_hunyuan_i2v
```
