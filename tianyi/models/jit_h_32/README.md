# JiT-H/32

Generate 512 × 512 class-conditioned images on one A100 using the pinned JiT pipeline. The archived configuration used the ImageNet golden retriever class, 50 denoising steps, guidance 2.3, and Heun shift 4.0. [Model](https://huggingface.co/BiliSakura/JiT-diffusers)

```sh
GPU_ID=0 bash tianyi/models/jit_h_32/run.sh --class-label "golden retriever" --seed 42 --output-dir /outputs/jit_h_32
```

The archived evaluation resized 100 outputs to 256 × 256 with Lanczos and compared them with all 50 golden retriever JPEGs from the pinned ImageNet validation split. FID was **87.90062678914127** and KID was **0.012873008769132683**. This result covers one class. The dataset is subject to ImageNet access terms. [ImageNet validation repack](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256/tree/1bd0400450249a7fe90c0aece37d0d03e7ea956a)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model jit_h_32
```
