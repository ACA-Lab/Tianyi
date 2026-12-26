# Taiyi Stable Diffusion 1B Chinese v0.1 on MLU590

[Taiyi Stable Diffusion 1B Chinese v0.1](https://huggingface.co/IDEA-CCNL/Taiyi-Stable-Diffusion-1B-Chinese-v0.1/tree/8de752b2bb2f8a951d16654254a3a46568c8584b)
pairs a Chinese BERT encoder with Stable Diffusion. Try a Chinese
description for inference. GenEval keeps its original English prompts.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/taiyi_sd_1b_chinese/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/taiyi_sd_1b_chinese/run.sh \
    --prompt '阳光穿过竹林，石板小路通向一座凉亭' \
    --seed 42 --output /outputs/bamboo.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model taiyi_sd_1b_chinese
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
