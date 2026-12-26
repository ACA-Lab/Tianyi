# Classic Anim Diffusion on MLU590

This Stable Diffusion fine-tune is trained for hand-drawn animation-style illustrations. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/nitrosocke/classic-anim-diffusion/tree/2a87c712e950fd8b77b2b702a8b707adddf5fa69)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/classic_anim_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/classic_anim_diffusion/run.sh \
  --prompt 'a hillside village with a windmill, classic disney style' --seed 42 --output /outputs/classic_anim_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.58750**, with 78/80 and 4/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model classic_anim_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/classic_anim_diffusion/geneval100-mlu590/`.
