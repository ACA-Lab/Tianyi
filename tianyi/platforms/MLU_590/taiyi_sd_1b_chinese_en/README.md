# Taiyi Stable Diffusion 1B Chinese EN v0.1 on MLU590

[Taiyi Stable Diffusion 1B Chinese EN v0.1](https://huggingface.co/IDEA-CCNL/Taiyi-Stable-Diffusion-1B-Chinese-EN-v0.1/tree/edfde337ac61b4647c18c6c15f9b6e704dfd54c0)
accepts Chinese and English prompts. The example uses the CLIP text
encoder that ships with the Chinese EN checkpoint.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/taiyi_sd_1b_chinese_en/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/taiyi_sd_1b_chinese_en/run.sh \
    --prompt '小桥流水，远处有几间白墙黑瓦的房子' \
    --seed 42 --output /outputs/bridge.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model taiyi_sd_1b_chinese_en
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
