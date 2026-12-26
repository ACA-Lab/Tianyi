# InvSR on MLU590

InvSR restores images at 4× resolution using a learned noise predictor and Stable Diffusion Turbo. This entry uses the v5 predictor, one inversion step at timestep 200, guidance 1 and a tiled VAE. [InvSR source](https://github.com/zsyOAOA/InvSR/tree/609788cd076f1990e38d3912092ca67286e1e0bc) · [v5 predictor](https://huggingface.co/OAOA/InvSR/tree/d14acc02ce3cabf5371aba90389d75f06fe48964) · [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo/tree/b261bac6fd2cf515557d5d0707481eafa0485ec2)

## Inference

Both checkpoints are downloaded on the first run.

Example input · [bench-128.png](../../../models/invsr/bench-128.png)

```sh
bash tianyi/platforms/MLU_590/invsr/run.sh \
  --image /workspace/tianyi/models/invsr/bench-128.png \
  --output /outputs/invsr/restored.png --seed 42
```

## Evaluation

The evaluator downloads the 96 Wikimedia Commons portraits, restores each 64 × 64 input to 256 × 256, and averages per-image RGB PSNR. The archived MLU590 v5 run scored **21.459865 dB**. [Dataset and protocol](../../../../evaluation/invsr/README.md)

```sh
python3 evaluation/invsr/evaluate_MLU590.py --model invsr
```

Restored images, per-image scores and `metrics.json` go to `outputs/invsr/commons-x4-mlu590/`.
