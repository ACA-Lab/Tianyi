# PCM SDXL Normal CFG 4-Step on MLU590

[PCM](https://huggingface.co/wangfuyun/PCM_Weights) is a LoRA that reduces SDXL generation to four denoising steps. The MLU590 runner uses the [A100 configuration](../../../models/pcm_sdxl_normalcfg_4step/config.json) with LoRA scale 1, trailing DDIM timesteps and guidance 3.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the SDXL base and PCM adapter from Hugging Face. It generates one 512 × 512 image in FP16.

```sh
bash tianyi/platforms/MLU_590/pcm_sdxl_normalcfg_4step/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141. The CPU scorer accepted 20 of 80 single-object images and 0 of 20 two-object images. The mean category accuracy was **0.125** on MLU590 and **0.13125** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pcm_sdxl_normalcfg_4step
```
