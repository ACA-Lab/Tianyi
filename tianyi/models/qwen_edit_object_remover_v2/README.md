# Qwen Edit 2511 Object Remover V2

Each RGB fixture is passed at its original size. Inference prepends `Remove the red highlighted object from the scene.` and a space to the instruction. The judge reads the original instruction. Outputs are requested at 768 × 768. The adapter weight is 1. Sampling uses 20 steps and true CFG 4.

Example input · [marked-sign.png](marked-sign.png)

```sh
bash tianyi/models/qwen_edit_object_remover_v2/run.sh \
  --image /workspace/tianyi/models/qwen_edit_object_remover_v2/marked-sign.png \
  --prompt 'Remove the marked sign and keep the bench.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_object_remover_v2
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.36.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [LoRA revision](https://huggingface.co/prithivMLmods/QIE-2511-Object-Remover-v2/tree/f3782a831cd513148cc02512684e4602972649c9)

Archived run `M001577-edit-667` generated and scored all 50 images. Its ImgEdit Judge mean was **3.28/5 (0.656)**. The 12 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
