# FLUX.2 Klein Ghost Mannequin

Apply the rank-256 adapter at weight 0.85 on the BF16 FLUX.2 Klein Base 9B pipeline with model CPU offload. The archived text-to-image evaluation used the original GenEval prompts without a trigger prefix or reference image. Access to the base requires acceptance of its model terms. The archived run used 1024 × 1024 images, 25 steps, guidance 3 and a CUDA generator. [Adapter](https://huggingface.co/nhathoangfoto/FLUX.2-klein-ghost-mannequin/tree/76c45c81ce3bedb4774e89cefd34fe3f96273b67) · [Base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3) · [Configuration](config.json)

```sh
bash tianyi/models/klein_ghost_mannequin/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/klein_ghost_mannequin/bench.png
```

GenEval accepted 77/80 single-object images and 14/20 two-object images. Mean category accuracy was **0.83125**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model klein_ghost_mannequin
```
