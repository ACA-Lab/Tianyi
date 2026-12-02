# Haru no Sumi

The archived A100 run generated 512 × 512 ink-style images with the released SD 1.5 checkpoint, its VAE, a separate CLIP encoder, 20 PNDM steps, guidance scale 7.5 and a seeded CUDA generator. GenEval measures object detection on the benchmark prompts. Its detector can miss objects in these stylized images. [Model release](https://huggingface.co/DeltaAtlas/Haru_no_Sumi/tree/66dceeb97e5cbc42ddd602048857c780ae546118) · [Generation settings](config.json)

```bash
bash tianyi/models/haru_no_sumi/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/haru_no_sumi/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.0625**, with 10 of 80 single-object prompts and 0 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model haru_no_sumi
```
