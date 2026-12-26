# JoyAI Image Edit on MLU590

JoyAI edits an RGB image from a text instruction. The Diffusers pipeline
loads the transformer, Qwen3-VL encoder and Wan VAE from a pinned Hugging Face
snapshot. It samples in BF16 with 40 FlowMatch Euler steps and guidance 4.
[Model card](https://huggingface.co/jdopensource/JoyAI-Image-Edit-Diffusers/tree/4b41fb25d961f37668750178ccbb380da326201c)

## Inference

Diffusers moves each model component to the card for its forward pass.

Example input · [castle.jpg](../../../models/joyai_image_edit/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/joyai_image_edit/run.sh \
  --image /workspace/tianyi/models/joyai_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

The evaluator downloads the 50 ImgEdit inputs and runs ImgEdit Judge on MLU590.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model joyai_image_edit
```
