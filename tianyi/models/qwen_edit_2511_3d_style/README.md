# Qwen Edit 2511 3D Style

Each RGB fixture is passed at its original size. Outputs are requested at 768 × 768. The adapter weight is 1. Sampling uses 20 steps and true CFG 1.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_edit_2511_3d_style/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_3d_style/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2511_3d_style
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.36.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [LoRA revision](https://huggingface.co/tori29umai/QwenImageEdit2511_LoRA/tree/3ca05a1ece5606d4de68ebc564d46713fd77e549)

Archived run `M002094-edit-09` generated and scored all 50 images. Its ImgEdit Judge mean was **3.38/5 (0.676)**. The 19 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
