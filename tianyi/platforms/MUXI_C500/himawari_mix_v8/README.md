# HimawariMix v8 on MetaX C500

[HimawariMix v8](https://huggingface.co/natsusakiyomi/HimawariMixs/tree/e722375733804072dd6c2cc77cd4cdf12faa3292/HimawariMix-v8)
generates anime illustrations from text. The runner uses the
[A100 configuration](../../../models/himawari_mix_v8/config.json)
and loads the text encoder, UNet and VAE in FP16. It generates a
512 × 512 image with 50 PNDM steps, guidance 7.5 and an empty negative prompt.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The runner
downloads the checkpoint from Hugging Face and the
[SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/himawari_mix_v8/run.sh \
  --prompt 'a garden of sunflowers at sunset' --seed 42 --output /outputs/garden.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts with CPU seeds 42–141. C500 scored 0.75625 and A100 scored 0.7375.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model himawari_mix_v8
```
