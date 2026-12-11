# QuantFunc Nunchaku Qwen-Image-2512 INT4 on MLU590

This release combines the INT4 Qwen-Image-2512 transformer with rank-256 corrections and the BF16 Qwen components. It shares the dynamic group-64 kernels with Nunchaku Qwen-Image on MLU590. The archived run used 1664 × 928 images, 50 steps, true CFG 4, the single-space negative prompt and a CPU seed generator. [Transformer](https://huggingface.co/QuantFunc/Nunchaku-Qwen-Image-2512/tree/f83063730037351fdb02f1d4b91f0d66aed47659) · [Base](https://huggingface.co/Qwen/Qwen-Image-2512/tree/25468b98e3276ca6700de15c6628e51b7de54a26)

```sh
bash tianyi/platforms/MLU_590/quantfunc_nunchaku_qwen_image_2512/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/quantfunc_nunchaku_qwen_image_2512/bench.png
```

On the same 100 GenEval prompts, MLU590 scored **0.975** and A100 scored **1.0**. The MLU entry generates the images and uses the CPU GenEval scorer. [GenEval](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model quantfunc_nunchaku_qwen_image_2512
```
