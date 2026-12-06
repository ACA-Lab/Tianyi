# Robo Diffusion on MLU590

Robo Diffusion is a Stable Diffusion fine-tune for illustrated robots and mechanical characters. The runner loads the released Diffusers components in FP16 and generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/nousr/robo-diffusion/tree/f34081d7b345032399802bde14c8944dc582788f)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/robo_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/robo_diffusion/run.sh \
  --prompt 'a friendly robot carrying a potted fern' --seed 42 --output /outputs/robo_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.63125**, with 77/80 and 6/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model robo_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/robo_diffusion/geneval100-mlu590/`.
