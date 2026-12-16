# LTX 2.3 FP8 Quants on MLU590

[Hippotes’ LTX 2.3 weights](https://huggingface.co/Hippotes/LTX-2.3-quants/tree/a33479850859ba43185520e6b05c36dee3f38dee) pair the FP8 Dev checkpoint with a rank-128 distilled LoRA. The [A100 workflow](../../../models/ltx23_quants/workflow.json) applies the LoRA at strength 1 and generates audio and 121 video frames at 960 × 544 and 24 fps.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The launcher downloads the [checkpoint, LoRA and Gemma encoder](../../../models/ltx23_quants/config.json) from Hugging Face. Both platforms use eight Euler ancestral CFG++ steps, the LTXV schedule and guidance 1. The MLU runs the denoiser in BF16.

```sh
bash tianyi/platforms/MLU_590/ltx23_quants/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx23_quants/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips with seeds 42–56. The 16-dimension mean was **0.562477** on MLU590 and **0.559336** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_quants
```
