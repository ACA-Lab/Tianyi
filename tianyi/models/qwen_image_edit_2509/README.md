# Qwen-Image-Edit-2509

M001661 uses BF16 precision and sequential CPU offload on one A100. The original ImgEdit-Bench run passed each source as a one-image list, with 40 steps, true CFG 4 and guidance 1. The launcher selects the archived Diffusers development version with Transformers 5.8.1. [Checkpoint](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [Diffusers revision](https://github.com/huggingface/diffusers/tree/1d5d056ecff3a8c1d887a7dd1aa66ca4a0323458)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_image_edit_2509/run.sh \
  --image /workspace/tianyi/models/qwen_image_edit_2509/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model qwen_image_edit_2509
```

The archived ImgEdit-Bench run scored 50 original instructions using seeds 42–91. The judge mean was **3.83/5 = 0.766**, including 14 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
