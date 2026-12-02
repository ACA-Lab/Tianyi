# LongAnimateDiff

The 32-frame motion module runs with the SD 1.5 EMA checkpoint on one A100. The archived Diffusers run used the default motion scale of 1, 30 DDIM steps, guidance 7.5 and a CUDA generator at 512 × 512 and 8 fps. [Publisher’s model](https://huggingface.co/Lightricks/LongAnimateDiff/tree/673284ae54dcfffa2ede56fa12d59233f50a1395) · [Sampling settings](config.json)

```sh
bash tianyi/models/long_animatediff/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/long_animatediff/sample.mp4
```

The 15-video evaluation scored **0.691704** across 16 VBench dimensions. [Evaluation protocol and dataset](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model long_animatediff
```
