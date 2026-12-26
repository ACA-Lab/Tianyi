# Depth Reference Fusion on MLU590

This FLUX.1 Kontext LoRA edits an RGB image using a text instruction.
The BF16 pipeline moves one model component at a time onto the MLU and
decodes the result in tiles. Initial noise uses a CPU approximation of
CUDA Philox.

## Inference

Run from the repository root
to fetch [Kontext dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
and the [LoRA](https://huggingface.co/thedeoxen/FLUX.1-Kontext-dev-reference-depth-fusion-LORA/tree/aae28c900c9b1566a944253f054990b5fbb1e64f).
The [A100 configuration](../../../models/depth_reference_fusion_kontext_lora/config.json)
uses 28 steps, guidance 2.5 and automatic resizing up to 1,048,576 pixels.

Example input · [castle.jpg](../../../models/depth_reference_fusion_kontext_lora/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/depth_reference_fusion_kontext_lora/run.sh \
  --image /workspace/tianyi/models/depth_reference_fusion_kontext_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/depth_reference_fusion_kontext_lora/winter.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model depth_reference_fusion_kontext_lora
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scored 50 edits.
The mean was **3.54/5 (0.708)** on MLU590 and **3.62/5 (0.724)** on A100.
Scoring the A100 images again on MLU590 gave 0.696, with dimension
scores changing on 10 of the 50 images.
