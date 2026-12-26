# FLUX.2 Klein 9B Consistency LoRA

The runner passes the original RGB fixture and unchanged instruction to the BF16 Klein pipeline with model CPU offload. The named adapter uses scale 0.8. Sampling uses 1024 × 1024 output, 4 steps, guidance 1.0 and the fixture’s CUDA seed. The 22 base pipeline files match the [archived base release](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-9B/files?Revision=429fffab3014811a56c21359f408a155e0bda9e1). Accept the gated base-model license before running. [Adapter revision](https://huggingface.co/dx8152/Flux2-Klein-9B-Consistency/tree/8df0c7338cf68cfcd89ca7e461fe679905634607) · [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/klein_9b_consistency_lora/run.sh \
  --image /workspace/tianyi/models/klein_9b_consistency_lora/castle.jpg \
  --prompt 'Turn the castle into a pencil drawing.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_9b_consistency_lora
```

Archived run `M000543-edit-05` generated and scored all 50 images. Its ImgEdit Judge mean was **3.86/5 (0.772)**. The 13 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
