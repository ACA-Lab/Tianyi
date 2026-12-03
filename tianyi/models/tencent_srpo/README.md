# Tencent SRPO

Load the BF16 FLUX.1-dev pipeline and replace its complete transformer state with the publisher’s SRPO checkpoint. The A100 run used model CPU offload and VAE tiling. The archived run used 1024 × 1024 images, 50 steps, guidance 3.5 and a CPU generator. [SRPO weights](https://huggingface.co/tencent/SRPO/tree/1fb5c8025b3b7627323571e38c93e2bbba597432) · [Base model](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560) · [Configuration](config.json)

```sh
bash tianyi/models/tencent_srpo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/tencent_srpo/bench.png
```

GenEval accepted 79/80 single-object images and 16/20 two-object images. Mean category accuracy was **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model tencent_srpo
```
