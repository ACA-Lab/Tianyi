# Virtual Try-On Kontext LoRA

The single A100 run loaded the adapter on the BF16 FLUX.1 Kontext base at weight 1, moved the pipeline to CUDA, then fused the adapter. Each full RGB source supplies its own width and height. Kontext uses its native area and resize defaults, 28 steps, guidance 2.5 and a CPU-seeded generator. The model sees the prefix `wear it ` before the original instruction. The Judge receives the original instruction. [Adapter revision](https://huggingface.co/ovi054/virtual-tryon-kontext-lora/tree/b6a6fad949117db9a8eba3ece97ac6e53aa904bd) · [Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/files?Revision=5c690de7673c75afa6fa81d0f5f198216f088d33)

Example input · [outfit-board.png](outfit-board.png)

```sh
bash tianyi/models/virtual_tryon_kontext_lora/run.sh \
  --image /workspace/tianyi/models/virtual_tryon_kontext_lora/outfit-board.png \
  --prompt 'Put the reference outfit on the person.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model virtual_tryon_kontext_lora
```

Run `M001511-edit-126` scored the 50 general ImgEdit fixtures. The ImgEdit Judge mean was **3.43/5 (0.686)**. Fourteen responses violated the rubric’s ordering constraint and retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
