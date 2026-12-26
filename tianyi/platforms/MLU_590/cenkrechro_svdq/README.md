# CenKreChro V2.3 SVDQ on MLU590

[CenKreChro V2.3](https://huggingface.co/spooknik/CenKreChro-SVDQ/tree/ae6c18a8054fd7ffb2d80429a5a4b88c8467416f) is a FLUX text-to-image model. It uses an INT4 transformer with a rank-32 residual. The [A100 settings](../../../models/cenkrechro_svdq/config.json) produce a 1024 × 1024 image in 28 steps with guidance 3.5.

## Inference

The first run downloads the transformer from Hugging Face and the FLUX.1-dev encoders, VAE and scheduler from ModelScope. The CPU holds the transformer weights between steps. The MLU loads and runs one block at a time.

```sh
bash tianyi/platforms/MLU_590/cenkrechro_svdq/run.sh \
    --prompt 'A red bicycle leaning against a stone wall' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 and scores them on CPU. The mean of the single-object and two-object accuracies was **0.95625** on MLU590 and **0.98750** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model cenkrechro_svdq
```
