# SANA-Sprint 0.6B Teacher

Generate an image on one NVIDIA A100 with the SANA-Sprint teacher checkpoint. The published model packages a Gemma 2 text encoder, the 0.6B SANA transformer and the DC autoencoder. The archived run generated 512 × 512 images using FP16, 50 DPM-Solver multistep iterations, guidance scale 7.5 and a seeded CPU generator. [Model release](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_teacher_diffusers/tree/f00634c16ca31b8bd68a938516caeac766192fc2) · [Generation settings](config.json)

```bash
bash tianyi/models/sana_sprint_0_6b_teacher/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sana_sprint_0_6b_teacher/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.925**, with 80 of 80 single-object prompts and 17 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model sana_sprint_0_6b_teacher
```
