# ABot-World 0.5B LF

Roll out a scene from an initial image and a prompt using the [ABot-World LF checkpoint](https://huggingface.co/acvlab/ABot-World-0-5B-LF). The runner downloads the pinned checkpoints and uses one A100 in BF16. It advances with the `W` action for two blocks, with four denoising steps per block. The TAE decoder writes a 1280 × 704 clip with 21 frames at 12 fps.

Example input · [path.jpg](path.jpg)

```bash
bash tianyi/models/abot_world_0_5b_lf/run.sh \
    --image /workspace/tianyi/models/abot_world_0_5b_lf/path.jpg --prompt "A stone castle above a rocky hillside" \
    --seed 42 --output outputs/forest.mp4
```

The archived score across ten VBench-I2V dimensions was **0.797446**, with all 15 condition images and decoded clips present.

```bash
python3 evaluation/vbench_i2v/evaluate.py --model abot_world_0_5b_lf
```
