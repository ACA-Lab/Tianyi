# Qwen Edit 2509 Photous

Each RGB fixture is passed at its original size. Outputs are requested at 1024 × 1024. The adapter weight is 1. Sampling uses 40 steps and true CFG 4.

Example input · [portrait.jpg](portrait.jpg)

```sh
bash tianyi/models/qwen_edit_2509_photous/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2509_photous/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2509_photous
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.36.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [LoRA revision](https://huggingface.co/joyfox/Qwen-Image-Edit-2509-photous/tree/7d0d3594e6ef74d1c4c65d26f9879dc85e081a87)

Archived run `M000967-edit-07` generated and scored all 50 images. Its ImgEdit Judge mean was **3.80/5 (0.76)**. The 13 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
