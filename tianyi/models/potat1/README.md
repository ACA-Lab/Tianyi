# Potat1

Load the complete TextToVideoSD checkpoint in FP16 on one A100 with its DDIM scheduler. The A100 evaluation used 30 steps and guidance 8. Each clip has 12 frames at 576 × 320 and 4 FPS. [Published weights](https://huggingface.co/camenduru/potat1/tree/0025067347b65c89c56353259c41912b5de6fe7e) · [Sampling settings](config.json)

```bash
bash tianyi/models/potat1/run.sh --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/potat1/swimmer.mp4
```

All 15 videos decoded. The mean over the 16 VBench dimensions was **0.735506**. [VBench evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model potat1
```
