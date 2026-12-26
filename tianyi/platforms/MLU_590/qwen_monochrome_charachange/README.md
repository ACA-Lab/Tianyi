# Qwen Image Edit 2511 Monochrome Charachange on MLU590

This Qwen Image Edit adapter replaces the character in a source image using a second image for the replacement's appearance. Inference resizes both inputs to 512 × 512 and runs 16 steps in BF16 with sequential CPU offload.

## Inference

The launcher downloads the base model and `rch2_004` adapter from Hugging Face and writes a 768 × 768 result to `outputs/replacement.png`.

Example inputs · [avatar.png](../../../models/qwen_monochrome_charachange/avatar.png) · [mannequin.png](../../../models/qwen_monochrome_charachange/mannequin.png)

```sh
bash tianyi/platforms/MLU_590/qwen_monochrome_charachange/run.sh \
  --image /workspace/tianyi/models/qwen_monochrome_charachange/avatar.png \
          /workspace/tianyi/models/qwen_monochrome_charachange/mannequin.png \
  --prompt 'Replace the character in the first image with the one in the second image.' \
  --seed 42 --output /outputs/replacement.png
```

## Evaluation

The [character replacement benchmark](../../../../evaluation/character_replacement/README.md) downloads 50 pairs and their target images. The MLU590 Judge scores each result against the two originals and the paired target. The archived normalized score was **0.718**. The evaluator saves `metrics.json` under `outputs/qwen_monochrome_charachange/character-replacement50-mlu590/`.

```sh
python3 evaluation/character_replacement/evaluate_MLU590.py --model qwen_monochrome_charachange
```
