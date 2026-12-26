# Calcuis LTXV 0.9.6 Dev F16 on MLU590

Calcuis LTXV 0.9.6 generates short videos from text. The shared image downloads the Dev F16 GGUF denoiser, FP16 T5 and PIG VAE from Hugging Face. The ComfyUI workflow runs 30 `res_multistep` steps with guidance 3 and writes 65 frames at 512 × 512. [Checkpoint](https://huggingface.co/calcuis/ltxv0.9.6-gguf/tree/9692cc60d9cd6cf5986bf1d5a7eb1acc5856da81) · [Workflow](../../../models/calcuis_ltxv_096_dev_f16/workflow.json)

## Inference

Run from the repository root. FFmpeg encodes the PNG frames as a 24 fps MP4.

```sh
bash tianyi/platforms/MLU_590/calcuis_ltxv_096_dev_f16/run.sh \
  --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

The evaluator uses the 15 fixed VBench prompts and scores all 16 dimensions. The three CLIP dimensions run on MLU590 with the archived mixed dtype, and the other dimensions run on CPU. The archived mean was **0.546726**. [VBench protocol](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model calcuis_ltxv_096_dev_f16
```
