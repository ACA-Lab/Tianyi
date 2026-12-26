# Qwen Edit 2511 Extract Outfit

Each RGB fixture is passed at its original size. Inference prepends `Extract the clothing and create a flat mockup.` and a space to the instruction. The judge reads the original instruction. The adapter weight is 1. Sampling uses 40 steps and true CFG 4.

Example input · [mannequin.png](mannequin.png)

```sh
bash tianyi/models/qwen_edit_extract_outfit/run.sh \
  --image /workspace/tianyi/models/qwen_edit_extract_outfit/mannequin.png \
  --prompt 'Show the yellow shirt on a plain white background.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_extract_outfit
```

The single-A100 run used BF16 weights, sequential CPU offload and a CPU generator seeded per fixture. The software versions were Diffusers 0.39.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [LoRA revision](https://huggingface.co/prithivMLmods/QIE-2511-Extract-Outfit/tree/cc7fa5def5805e776fafd5f934e2fbfe042d51a6)

Archived run `M001576-edit-10` generated and scored all 50 images. Its ImgEdit Judge mean was **2.20/5 (0.44)**. The 6 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
