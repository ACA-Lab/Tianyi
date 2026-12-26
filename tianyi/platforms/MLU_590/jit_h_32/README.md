# JiT-H/32 on MLU590

[JiT-H/32](https://huggingface.co/BiliSakura/JiT-diffusers/tree/55bc0293ad8e4de5b94f9728e8d3663814c10bb7/JiT-H-32) is a class-conditioned image generator. It denoises 32 × 32 pixel patches to produce a 512 × 512 image. The default class is golden retriever (ImageNet 207).

## Inference

Run from the repository root with the shared MLU590 image and [A100 noise tables](../chronoedit_14b/README.md#inference). The first run downloads the checkpoint and custom pipeline from Hugging Face. The [A100 settings](../../../models/jit_h_32/config.json) use FP32, 50 FlowMatch Heun steps, shift 4 and guidance scale 2.3.

```sh
bash tianyi/platforms/MLU_590/jit_h_32/run.sh --class-label "golden retriever" --seed 42 --output-dir /outputs/jit_h_32
```

## Evaluation

```sh
python3 evaluation/clean_fid/evaluate_MLU590.py --model jit_h_32
```

The evaluator generates 100 images with seeds 42–141 and resizes them to 256 × 256 with Lanczos. Clean-FID runs on the CPU against [50 validation photos](../../../../evaluation/imagenet_class_fid/golden_retriever_256.csv) from the [ImageNet validation split](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256/tree/1bd0400450249a7fe90c0aece37d0d03e7ea956a). The score covers this one class.
