# General Remover Kontext LoRA

The archived protocol, `m001953-author-object-removal50-v1`, uses the same 50 source images and seeds as ImgEdit50. Each has a dedicated instruction to remove a named object. The generator receives that instruction and the Judge uses the removal rubric with the same text. The target for each image is recorded in [imgedit_instructions.json](imgedit_instructions.json).

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/general_remover_kontext_lora/run.sh \
  --image /workspace/tianyi/models/general_remover_kontext_lora/castle.jpg \
  --prompt 'Remove the tallest tower from the castle.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model general_remover_kontext_lora
```

The BF16 FLUX.1 Kontext pipeline uses Diffusers 0.39.0, Transformers 4.56.0, model CPU offload, 28 steps, guidance 2.5, automatic sizing and each fixture's CUDA seed. [LoRA revision](https://huggingface.co/starsfriday/Kontext-Remover-General-LoRA/tree/c3a545596e31939077bfa7782e71cffdeac8e324) · [Base revision](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Archived run `M001953-edit-28` generated and scored all 50 removal tasks. Its removal-task Judge mean was **3.23/5 (0.646)**. The 2 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
