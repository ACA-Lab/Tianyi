# Krea 2 Turbo HD V1 mixed FP8 on MLU590

Krea 2 Turbo HD V1 is a text-to-image checkpoint with its own HD VAE. It uses the scaled FP8 Qwen3-VL text encoder and the same ComfyUI workflow as A100. The MLU590 runtime keeps FP8 weights resident and decodes them for each linear operation. It generates 1280 × 720 images with eight ER-SDE steps, CFG 1 and the simple schedule. [Checkpoint and VAE](https://huggingface.co/wikeeyang/Krea2-Turbo-HD-V1/tree/4ebaa9abc4145ad1176099e5d7f8d491fc016e34) · [Workflow](../../../models/krea_2_turbo_hd_fp8/workflow.json)

```sh
bash tianyi/platforms/MLU_590/krea_2_turbo_hd_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_turbo_hd_fp8/bench.png
```

On the shared 100-prompt GenEval set, MLU590 scored **0.94375** and A100 scored **0.96875**. The command generates images on MLU590 and scores them on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model krea_2_turbo_hd_fp8
```
