# Qwen Edit 2511 Anime

Each RGB fixture is passed at its original size. Inference prepends `Transform into anime. ` to the instruction and renders a 768 × 768 image. The judge uses the original instruction. The adapter weight is 1. Sampling uses 20 steps and true CFG 1.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_edit_2511_anime/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_anime/castle.jpg \
  --prompt 'Give the castle an anime background style.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2511_anime
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The archived software versions were Diffusers 0.36.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [LoRA revision](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Anime/tree/977f8c2ed22c8581c8750370bfce34058b253598)

Archived run `M001580-edit-17` generated and scored all 50 images. Its ImgEdit Judge mean was **2.87/5 (0.574)**. The 9 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
