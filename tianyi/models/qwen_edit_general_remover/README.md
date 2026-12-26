# Qwen Edit General Remover

Each input is converted to RGB and resized to 512 × 512 using the Pillow default for RGB images. The adapter weight is 1. Sampling uses 50 steps and true CFG 4.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_edit_general_remover/run.sh \
  --image /workspace/tianyi/models/qwen_edit_general_remover/castle.jpg \
  --prompt 'Remove the tallest tower from the castle.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_general_remover
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The archived software versions were Diffusers 0.36.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) · [LoRA revision](https://huggingface.co/starsfriday/Qwen-Image-Edit-Remover-General-LoRA/tree/56f3e54794cfd0181ad18e40fe144cebff014708)

Archived run `M001956-edit-14` generated and scored all 50 images. Its ImgEdit Judge mean was **3.20/5 (0.64)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
