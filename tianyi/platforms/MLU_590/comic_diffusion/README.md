# Comic Diffusion on MLU590

Comic Diffusion is a Stable Diffusion fine-tune for comic-book illustrations. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/ogkalu/Comic-Diffusion/tree/ff684f581ab24e094e2055d9422e9ee076d139a8)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/comic_diffusion/sample.png`.

```sh
bash tianyi/platforms/MLU_590/comic_diffusion/run.sh \
  --prompt 'a comic panel of a cat looking out a train window' --seed 42 --output /outputs/comic_diffusion/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.61250**, with 78/80 and 5/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model comic_diffusion
```

Images, detector results and `geneval_metrics.json` go to `outputs/comic_diffusion/geneval100-mlu590/`.
