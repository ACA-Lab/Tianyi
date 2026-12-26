# Qwen Edit 2511 Object Remover

The model receives the RGB fixture at its original size with the original instruction and renders a 768 × 768 image. The adapter weight is 1. The archived negative prompt names a red toy car and its driver. It is kept for all 50 requests. Sampling uses 24 steps and true CFG 4.

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/qwen_edit_2511_object_remover/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_object_remover/castle.jpg \
  --prompt 'Remove the tallest tower from the castle.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2511_object_remover
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The archived software versions were Diffusers 0.36.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [LoRA revision](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Object-Remover/tree/3d92218a37c01592db63ff95ea95bb07b4508ddb)

Archived run `M001583-edit-10` generated and scored all 50 images. Its ImgEdit Judge mean was **3.61/5 (0.722)**. The 14 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
