# FLUX Film Foto on MLU590

[Film Foto](https://huggingface.co/alvdansen/flux_film_foto/tree/6ffa851d880c9bfb75c70e8cc2092485c075148b) gives FLUX.1-dev images a film photography look. The [A100 configuration](../../../models/flux_film_foto/config.json) uses the LoRA at scale 1, 20 Euler steps and guidance 3.5. Each prompt produces one 512 × 512 image.

## Inference

Run from the repository root in the shared MLU590 image. The loader downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the LoRA from Hugging Face. Initial noise uses the [shared A100 tables](../chronoedit_14b/README.md#inference). The MLU keeps the noise schedule in FP32 and rounds each step size to BF16 before multiplying it by the model prediction.

```sh
bash tianyi/platforms/MLU_590/flux_film_foto/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_film_foto/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141. The CPU detector scored **0.75625** on MLU590 images. The archived A100 score was **0.775**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_film_foto
```
