# Qwen Edit 2511 Object Adder

The model receives the RGB fixture at its original size with the original instruction and renders a 768 × 768 image. The adapter weight is 1. Sampling uses 20 steps and true CFG 1.

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/qwen_edit_2511_object_adder/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_object_adder/bench.jpg \
  --prompt 'Add a red umbrella beside the bench.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2511_object_adder
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The archived software versions were Diffusers 0.36.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [LoRA revision](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Object-Adder/tree/b9ea9186aaf04011270165be06c4c5b22bc2b009)

Archived run `M001582-edit-1206` generated and scored all 50 images. Its ImgEdit Judge mean was **3.09/5 (0.618)**. The 17 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
