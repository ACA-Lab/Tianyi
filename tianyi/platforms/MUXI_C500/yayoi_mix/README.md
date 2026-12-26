# Yayoi Mix v2.8 beta on MetaX C500

[Yayoi Mix](https://huggingface.co/Kotajiro/yayoi_mix) is a Stable Diffusion
1.5 checkpoint for anime illustrations. It generates 512 × 512 images with
40 DPM++ SDE Karras steps and guidance 7. The VAE decodes in FP16.

## Inference

Follow the [C500 setup](../README.md#setup). The launcher downloads
`yayoi_mix_v28beta.fp16.safetensors` from Hugging Face and the
[SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/yayoi_mix/run.sh \
  --prompt 'a city street at sunset' --seed 42 --output /outputs/street.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#yayoi-mix-v28-beta-on-c500)
uses all 553 prompts. The CPU generator and the SDE sampler share the
same seed for each image.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model yayoi_mix --full
```
