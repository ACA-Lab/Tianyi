# SANA-Sprint 0.6B Teacher on MLU590

[SANA-Sprint 0.6B Teacher](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_0.6B_1024px_teacher_diffusers/blob/f00634c16ca31b8bd68a938516caeac766192fc2/README.md) is the text-to-image model used to train the distilled SANA-Sprint models.
This entry follows the teacher example with BF16 weights and 20 DPM-Solver++ steps.
The [shared settings](../../../models/sana_sprint_0_6b_teacher_bf16/config.json) use 1024 × 1024 images, guidance 4.5 and an empty negative prompt.

## Inference

From the repository root, run the command below. The first run downloads the model from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/sana_sprint_0_6b_teacher_bf16/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts. Both platforms draw the initial noise on the CPU with seeds 42–141.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sana_sprint_0_6b_teacher_bf16
```
