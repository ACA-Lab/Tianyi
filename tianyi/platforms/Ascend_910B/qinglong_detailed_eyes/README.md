# Qinglong Detailed Eyes on Ascend 910B

The runner downloads [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) and the [Detailed Eyes LoRA](https://huggingface.co/bdsqlsz/qinglong_DetailedEyes_Z-Image) from Hugging Face. It uses a LoRA weight of 0.8 and generates 512 × 512 images in eight steps.

```bash
bash tianyi/platforms/Ascend_910B/qinglong_detailed_eyes/run.sh --prompt 'a close-up portrait of a cat' --seed 42 --output /outputs/qinglong_detailed_eyes/cat.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model qinglong_detailed_eyes
```
