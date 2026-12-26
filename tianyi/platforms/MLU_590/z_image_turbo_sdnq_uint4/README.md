# Z-Image-Turbo SDNQ uint4 on MLU590

[Disty0's checkpoint](https://modelscope.cn/models/Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32/files?Revision=3d962627c7d9bcd05a84d0c8ddc85faab18af007)
compresses the text encoder and transformer to 4 bits with a rank-32 SVD
correction. SDNQ 0.2.6 reads the packed weights. The MLU runs each component
in BF16 and moves it back to host memory when it finishes.

## Inference

From the repository root, use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the checkpoint from ModelScope. The
[A100 configuration](../../../models/z_image_turbo_sdnq_uint4/config.json)
sets the resolution to 1024 × 1024 and uses 9 steps with guidance disabled.

```sh
bash tianyi/platforms/MLU_590/z_image_turbo_sdnq_uint4/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the same settings on
the first 100 prompts. The CPU generator uses seeds 42 through 141.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model z_image_turbo_sdnq_uint4
```
