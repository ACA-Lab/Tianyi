# MeshGPT Preview on MLU590

MeshGPT Preview turns a text prompt into an indexed triangle mesh. It uses
the released MeshGPT checkpoint and BGE text encoder in FP32, with greedy
decoding up to 1,500 tokens.
[Checkpoint](https://huggingface.co/MarcusLoren/MeshGPT-preview/tree/9946fdecfc29fbe58d82f75696e73b5a9969a9e4)

## Inference

```sh
bash tianyi/platforms/MLU_590/meshgpt_preview/run.sh \
    --prompt lamp --seed 42 --output /outputs/lamp.obj
```

## Evaluation

```sh
python3 evaluation/gso_trellis_text/evaluate_MLU590.py --model meshgpt_preview
```

The evaluator compares the lamp and table meshes to two category-matched GSO
scans using symmetric Chamfer-L1 after separate bounding-box normalization.
[Dataset and scoring](../../../../evaluation/gso_trellis_text/README.md)
