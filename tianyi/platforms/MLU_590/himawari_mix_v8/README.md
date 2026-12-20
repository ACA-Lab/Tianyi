# HimawariMix v8 on MLU590

[HimawariMix v8](https://huggingface.co/natsusakiyomi/HimawariMixs/tree/e722375733804072dd6c2cc77cd4cdf12faa3292) is a Stable Diffusion 1.5 checkpoint for anime-style illustrations. The launcher downloads the weights from Hugging Face and the [pipeline configuration](<https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc>) from ModelScope.

## Inference

Run from the repository root. The U-Net, text encoder and VAE all run in FP16.

```bash
bash tianyi/platforms/MLU_590/himawari_mix_v8/run.sh \
    --prompt 'a field of sunflowers, anime illustration' --seed 42 --output /outputs/himawari_mix_v8/sample.png
```

## GenEval

The [settings](../../../models/himawari_mix_v8/config.json) match the A100 benchmark at 512 × 512 with 50 PNDM steps, guidance 7.5 and seeds 42–141.

GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.71875** on MLU590 and **0.73750** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model himawari_mix_v8
```
