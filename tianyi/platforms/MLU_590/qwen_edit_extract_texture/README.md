# Qwen Edit 2509 Texture Extraction on MLU590

This LoRA extracts a material pattern from a photo. Name the object and
the texture in the prompt. The BF16 pipeline loads one layer at a time
onto the MLU and draws noise from a CPU generator.

## Inference

The runner downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)
and the [texture adapter](https://huggingface.co/tarn59/extract_texture_qwen_image_edit_2509/tree/978ac823e7c222d8579b7a5bb6208a2b18159cf7).
The [A100 configuration](../../../models/qwen_edit_extract_texture/config.json)
sets the adapter weight to 1.0, true CFG to 4.0 and guidance to 1.0.
Sampling takes 40 steps and uses one space as the negative prompt.

Example input · [castle.jpg](../../../models/qwen_edit_extract_texture/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/qwen_edit_extract_texture/run.sh \
  --image /workspace/tianyi/models/qwen_edit_extract_texture/castle.jpg \
  --prompt 'Extract rough brown brick texture from the castle tower. Extract into a texture image.' \
  --seed 42 --output /outputs/qwen_edit_extract_texture/brick.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_extract_texture
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) uses the 50
[texture extraction instructions](../../../models/qwen_edit_extract_texture/imgedit_instructions.json).
The mean was **2.94/5 (0.588)** on MLU590 and **2.83/5 (0.566)** on A100.
