# FLUX.2-dev Turbo

Load the publisher’s native Diffusers LoRA at scale 1 on the BF16 FLUX.2-dev base. The pipeline uses the eight frozen sigma values and sequential CPU offload on one A100. The archived run used 768 × 768 images, 8 steps, guidance 2.5 and a CPU generator. [Turbo weights](https://modelscope.cn/models/fal/FLUX.2-dev-Turbo/files?Revision=1e4255aa5f0831de8fa896f221d16ad3b2ed7c5d) · [FLUX.2-dev](https://modelscope.cn/models/black-forest-labs/FLUX.2-dev/files?Revision=d1515b987454c5d8cbbef6a21fcfc1d56ae3de7e) · [Configuration](config.json)

```sh
bash tianyi/models/fal_flux2_dev_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/fal_flux2_dev_turbo/bench.png
```

GenEval accepted 80/80 single-object images and 20/20 two-object images. Mean category accuracy was **1**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model fal_flux2_dev_turbo
```
