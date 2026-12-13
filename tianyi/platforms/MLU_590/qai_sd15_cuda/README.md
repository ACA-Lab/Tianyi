# Stable Diffusion 1.5 on MLU590

The [A100 reference for M001624](../../../models/qai_sd15_cuda/README.md) uses
the [Stable Diffusion 1.5 Diffusers weights](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files)
for text-to-image generation. The results here cover that checkpoint only.
Qualcomm's QNN binaries were not evaluated.

## Inference

Run from the repository root. The first run downloads the files pinned in the
[shared configuration](../../../models/qai_sd15_cuda/config.json) from ModelScope.
Both platforms use FP16, 512 × 512 pixels, 30 PNDM steps and guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/qai_sd15_cuda/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qai_sd15_cuda/bench.png
```

## GenEval

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images on MLU590
with seeds 42 through 141 and scores them on CPU. Each platform uses its own
random number generator, so matching seeds can produce different images.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model qai_sd15_cuda
```
