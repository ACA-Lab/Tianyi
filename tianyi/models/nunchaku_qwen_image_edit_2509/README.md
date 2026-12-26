# Nunchaku Qwen-Image-Edit-2509

M001395 uses a Nunchaku INT4 transformer, BF16 base components and model CPU offload on one A100. Its QwenImageEditPlusPipeline run used 40 steps, true CFG 4 and a single space as the negative prompt with Diffusers 0.36 and Transformers 4.56.2. Its base components match the [archived ModelScope revision](https://modelscope.cn/models/Qwen/Qwen-Image-Edit-2509/files?Revision=bf4d49e4351c996412ba6dbe39e0af68b836684b). [Transformer](https://huggingface.co/nunchaku-ai/nunchaku-qwen-image-edit-2509/tree/e93a5fb77403d02a5a73c7cc8707b292c6ebc659) · [Base components](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/nunchaku_qwen_image_edit_2509/run.sh \
  --image /workspace/tianyi/models/nunchaku_qwen_image_edit_2509/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model nunchaku_qwen_image_edit_2509
```

The archived ImgEdit-Bench run scored one source image per instruction using seeds 42–91. The mean across all 50 judge responses was **3.92/5 = 0.784**, including 15 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
