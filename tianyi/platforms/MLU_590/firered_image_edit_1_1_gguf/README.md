# FireRed-Image-Edit 1.1 GGUF on MLU590

This image-editing model uses the FireRed 1.1 Q4_K_M checkpoint with the Qwen Image text encoder and VAE. The ComfyUI workflow scales the source to one megapixel and runs 40 Euler steps with the simple schedule and CFG 4. [Checkpoint](https://huggingface.co/vantagewithai/FireRed-Image-Edit-1.1-GGUF/tree/6882be7fafd594a3655d9fbcf5474ef141c34a86)

## Inference

The shared MLU590 image downloads the pinned weights on the first run.

Example input · [castle.jpg](../../../models/firered_image_edit_1_1_gguf/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/firered_image_edit_1_1_gguf/run.sh \
  --image /workspace/tianyi/models/firered_image_edit_1_1_gguf/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --output /outputs/firered.png
```

## Evaluation

ImgEdit uses the fixed set of 50 images, instructions and seeds. The archived MLU590 run scored 0.762.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model firered_image_edit_1_1_gguf
```
