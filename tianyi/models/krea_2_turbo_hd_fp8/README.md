# Krea 2 Turbo HD V1 mixed FP8

Generate a 1280 × 720 image on one A100 with the publisher’s mixed FP8 transformer and HD VAE. The native ComfyUI workflow uses the scaled FP8 Qwen3-VL text encoder, zero negative conditioning and eight ER-SDE steps with CFG 1 and the simple schedule. [Checkpoint and VAE](https://huggingface.co/wikeeyang/Krea2-Turbo-HD-V1/tree/4ebaa9abc4145ad1176099e5d7f8d491fc016e34) · [Workflow](workflow.json)

```sh
bash tianyi/models/krea_2_turbo_hd_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_turbo_hd_fp8/bench.png
```

GenEval accepted 79/80 single-object and 19/20 two-object images. The mean category accuracy for this precision variant was **0.96875**. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model krea_2_turbo_hd_fp8
```
