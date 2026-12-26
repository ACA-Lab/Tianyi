# Qwen Edit 2509 Flat Log Color

The model receives a 512 × 512 RGB resize of the fixture. Inference prepends `flatcolor Desaturate the image and lower the contrast to create a flat, ungraded look similar to a camera's log profile. Preserve details in the highlights and shadows.` and a space to each request. The judge reads the original instruction. The adapter weight is 1. Sampling uses 12 steps, true CFG 4 and a single-space negative prompt.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_edit_flat_log_color/run.sh \
  --image /workspace/tianyi/models/qwen_edit_flat_log_color/castle.jpg \
  --prompt 'Enhance the colors and preserve the highlights.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_flat_log_color
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [LoRA revision](https://huggingface.co/tlennon-ie/QwenEdit2509-FlatLogColor/tree/82836e1fa60c19634981b6ff9463312ffe25530a)

Archived run `M002089-edit-05` generated and scored all 50 images. Its ImgEdit Judge mean was **2.97/5 (0.594)**. The 12 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
