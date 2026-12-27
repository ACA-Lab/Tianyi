# FLUX.2 Klein Ghost Mannequin on Ascend 910B

Generate a 1024 × 1024 image with [Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) and the [Ghost Mannequin LoRA](https://huggingface.co/nhathoangfoto/FLUX.2-klein-ghost-mannequin) at weight 0.85. Accept the base model license on Hugging Face before the first run.

```sh
bash tianyi/platforms/Ascend_910B/klein_ghost_mannequin/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/klein_ghost_mannequin.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```sh
python3 -m evaluation.geneval.evaluate_ascend910b --model klein_ghost_mannequin
```
