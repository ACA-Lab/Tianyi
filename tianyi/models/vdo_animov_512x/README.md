# VDO Animov 512x

The original adapter loaded the FP16 checkpoint on one A100 and rebuilt the DDIM scheduler from the checkpoint config. The A100 evaluation used 16 steps and guidance 7.5. Each clip has 8 frames at 448 × 256 and 8 FPS. [Published weights](https://huggingface.co/vdo/animov-512x/tree/b2b82ae626394cb326ad461d540a7dee4d116f6b) · [Sampling settings](config.json)

```bash
bash tianyi/models/vdo_animov_512x/run.sh --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/vdo_animov_512x/swimmer.mp4
```

All 15 videos decoded. The mean over the 16 VBench dimensions was **0.675764**. [VBench evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model vdo_animov_512x
```
