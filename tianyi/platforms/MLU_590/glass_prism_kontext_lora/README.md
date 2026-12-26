# Glass Prism Kontext LoRA on MLU590

Glass Prism edits an object to look like reflective glass. The BF16
Kontext pipeline takes the original RGB image and adds the glass prism
instruction to the prompt. It uses the [A100 configuration](../../../models/glass_prism_kontext_lora/config.json)
for the LoRA weight (1.0), 25 steps, guidance 3.5 and 512 × 512 output.

## Inference

Run from the repository root to fetch
[Kontext dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)
and the [LoRA](https://huggingface.co/drbaph/GlassPrism-kontext-LoRA/tree/428cf65289540b0d1cc3654ce7ae8ad5dec73054).

Example input · [castle.jpg](../../../models/glass_prism_kontext_lora/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/glass_prism_kontext_lora/run.sh \
  --image /workspace/tianyi/models/glass_prism_kontext_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/glass_prism_kontext_lora/glass.png
```

Both platforms draw the initial noise on CPU. For long sequences the MLU
computes attention in FP32 blocks of query rows, keeping every key and
value available to each row.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model glass_prism_kontext_lora
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scored all 50
edits. The mean was **2.41/5 (0.482)** on MLU590 and **2.33/5 (0.466)**
on A100. Rescoring the A100 images on MLU590 gave the same mean, with
dimension scores changing on six images.
