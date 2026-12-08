# FLUX.2-dev Turbo on MetaX C500

FLUX.2-dev Turbo uses a LoRA on the BF16 FLUX.2-dev text-to-image model. The C500 and A100 launchers share the same weights, sequential CPU offload, and eight sigma values. Both generate 768 × 768 images with guidance 2.5, LoRA scale 1, and a seeded CPU generator. [Turbo LoRA](https://modelscope.cn/models/fal/FLUX.2-dev-Turbo/files?Revision=1e4255aa5f0831de8fa896f221d16ad3b2ed7c5d) · [Base weights](https://modelscope.cn/models/black-forest-labs/FLUX.2-dev/files?Revision=d1515b987454c5d8cbbef6a21fcfc1d56ae3de7e)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the base and adapter from ModelScope. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/fal_flux2_dev_turbo/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The evaluator runs the 100 fixed GenEval prompts and scores object presence and counts. Both platforms scored **1.00000**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fal_flux2_dev_turbo
```
