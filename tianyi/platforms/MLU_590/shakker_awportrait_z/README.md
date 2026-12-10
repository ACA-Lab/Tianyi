# Shakker AWPortrait-Z on MLU590

AWPortrait-Z is a portrait LoRA for Z-Image-Turbo. The BF16 pipeline uses the unfused adapter at weight 1, generates 512 × 512 images in nine steps and takes a CPU seed. [Model](https://huggingface.co/Shakker-Labs/AWPortrait-Z/tree/9f264c4784cf3a9be4ba4769b9bb516d84905365) · [Settings](../../../models/shakker_awportrait_z/config.json)

```bash
bash tianyi/platforms/MLU_590/shakker_awportrait_z/run.sh --prompt 'Portrait of a woman beside a window' --seed 42 --output /outputs/shakker_awportrait_z/portrait.png
```

The 100-prompt GenEval retest scored **0.91875** on MLU590 with TF32 matmul disabled. The A100 run also scored **0.91875**.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_awportrait_z
```
