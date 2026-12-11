# Qinglong Detailed Eyes on MLU590

[Qinglong Detailed Eyes](https://huggingface.co/bdsqlsz/qinglong_DetailedEyes_Z-Image/tree/cf2ef7daebdb5c2c042ea09b59b429aeba1e3bb9) is a LoRA for improving eye detail in Z-Image-Turbo. The launcher downloads the adapter and the [base weights](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) from Hugging Face. Both platforms use BF16, LoRA weight 0.8, 512 × 512 output and eight FlowMatch Euler steps with guidance 0. The MLU implementation computes complex RoPE on the CPU and runs the denoiser on MLU590.

## Inference

```sh
bash tianyi/platforms/MLU_590/qinglong_detailed_eyes/run.sh --prompt 'portrait of a woman with green eyes' --seed 42 --output /outputs/portrait.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model qinglong_detailed_eyes
```

The archived 100-prompt GenEval scores were 0.94375 on MLU590 and 0.96875 on A100.
