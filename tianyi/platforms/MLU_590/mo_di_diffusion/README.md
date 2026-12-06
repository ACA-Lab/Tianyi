# Mo-Di Diffusion on MLU590

This Stable Diffusion fine-tune produces modern animation-style illustrations. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/nitrosocke/mo-di-diffusion/tree/e3106d24aa8c37bf856257daea2ae789eabc4d70)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/mo_di_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/mo_di_diffusion/run.sh \
  --prompt 'a baker decorating a cake, modern disney style' --seed 42 --output /outputs/mo_di_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.52500**, with 76/80 and 2/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model mo_di_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/mo_di_diffusion/geneval100-mlu590/`.
