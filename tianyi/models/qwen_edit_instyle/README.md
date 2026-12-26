# Qwen Image Edit InStyle

For every benchmark image the archived runner crops the rectangle (875, 400, 2015, 1570) in source pixels, then resizes it to 512 × 512 with Lanczos. For a fixture smaller than that rectangle, Pillow pads the out-of-bounds region with black. Inference prepends `Make an image in this style of ` to the original instruction. The judge receives the original fixture and instruction. InStyle 0.5 runs with 50 steps, true CFG 4 and a single-space negative prompt.

Example input · [flux-clay.jpg](flux-clay.jpg)

```sh
bash tianyi/models/qwen_edit_instyle/run.sh \
  --image /workspace/tianyi/models/qwen_edit_instyle/flux-clay.jpg \
  --prompt 'A small fishing boat at sunrise.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_instyle
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded for each fixture. The model uses Diffusers 0.36.0, Transformers 4.56.0 and PEFT 0.21.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) · [LoRA revision](https://huggingface.co/peteromallet/Qwen-Image-Edit-InStyle/tree/af620a5760ce25a92d0655ef071e11b200f31186)

Archived run `M001533-edit-12` generated and scored all 50 images. Its ImgEdit Judge mean was **3.10/5 (0.62)**. The 11 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
