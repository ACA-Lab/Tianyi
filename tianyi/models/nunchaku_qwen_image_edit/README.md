# Nunchaku Qwen-Image-Edit

M001394 uses a Nunchaku INT4 transformer, BF16 base components and model CPU offload on one A100. Its QwenImageEditPipeline run used 50 steps, true CFG 4 and a single space as the negative prompt with Diffusers 0.37 and Transformers 5.8.1. [Transformer](https://huggingface.co/nunchaku-ai/nunchaku-qwen-image-edit/tree/1e4b8c0dfe2309e67672cfc696fe0ebd3d0280d3) · [Base components](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/nunchaku_qwen_image_edit/run.sh \
  --image /workspace/tianyi/models/nunchaku_qwen_image_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model nunchaku_qwen_image_edit
```

The archived ImgEdit-Bench run scored one source image per instruction using seeds 42–91. The mean across all 50 judge responses was **3.93/5 = 0.786**, including 12 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
