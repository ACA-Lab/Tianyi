# OpenNiji-V2

The archived A100 evaluation used FP16 Stable Diffusion with CLIP ViT-L/14. It generated 512 × 512 images with 50 DDIM steps, guidance scale 7.5 and a seeded CPU generator. [Checkpoint](https://huggingface.co/ShoukanLabs/OpenNiji-V2/tree/0f080a619bd929385229d7009fe7c4a4a173bdf0) · [Sampling settings](config.json)

```bash
bash tianyi/models/open_niji_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/open_niji_v2.png
python3 evaluation/geneval/evaluate.py --model open_niji_v2
```

The archived [GenEval100](../../../evaluation/geneval/README.md) score is **0.7125**.
