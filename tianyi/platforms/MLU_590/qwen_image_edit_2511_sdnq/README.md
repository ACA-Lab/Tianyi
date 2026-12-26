# Qwen-Image-Edit-2511 SDNQ on MLU590

This Qwen Image Edit checkpoint uses UINT4 weights and rank-128 HQQ-SVD factors. The original ComfyUI graph uses INT8 matrix multiplication, with an INT32 accumulator on MLU590. The three pinned Hugging Face model files are downloaded on the first run. [Checkpoint](https://huggingface.co/kanttouchthis/Qwen-Image-Edit-2511-ComfyUI-SDNQ/tree/82dd404592f0461cd708e53c0b1b045a71c88d1e)

Example input · [castle.jpg](../../../models/qwen_image_edit_2511_sdnq/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/qwen_image_edit_2511_sdnq/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_2511_sdnq/castle.jpg \
  --prompt 'Render this scene in claymation style.' \
  --seed 42 --output /outputs/edited.png
```

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_image_edit_2511_sdnq
```

The ImgEdit run uses 50 source images and instructions. The workflow scales the source to 0.5 megapixels, then samples with Euler Simple for 20 steps at CFG 2.5.
