# Qwen-Image-Edit-2509-Fusion on MLU590

Qwen-Image-Edit-2509-Fusion adapts Qwen Image Edit for blending objects into a scene. The ComfyUI graph loads the Fusion and Lightning V1.1 LoRAs at strength 1. It retains FP8 weight storage and uses BF16 for model computation. [Author workflow](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-Fusion/tree/d93a7ff71904f71fe6d9f1a5784f6643b76f8e66)

Model files are downloaded from the pinned Hugging Face revisions on the first run.

Example input · [castle.jpg](../../../models/qwen_image_edit_2509_fusion/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/qwen_image_edit_2509_fusion/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_2509_fusion/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --output /outputs/fusion.png
```

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_image_edit_2509_fusion
```

ImgEdit uses 50 source images and instructions. The graph keeps the reference image proportions, samples with Euler Simple for eight steps at CFG 1, and draws the initial noise on CPU.
