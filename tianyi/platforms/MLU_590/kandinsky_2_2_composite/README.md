# Kandinsky 2.2 Composite on MLU590

Kandinsky 2.2 converts text to an image embedding with a prior, then uses a diffusion decoder to generate an image. The launcher downloads both FP16 checkpoints. At 512 × 512, the A100 GenEval preset uses 25 prior steps at guidance 1 and 50 decoder steps at guidance 7.5. Both stages share a seeded CPU generator. [Prior](https://huggingface.co/kandinsky-community/kandinsky-2-2-prior/tree/9fc51ad5732afc5d031724219d22e6c42179c5a8) · [Decoder](https://huggingface.co/kandinsky-community/kandinsky-2-2-decoder/tree/9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3)

## Inference

```sh
tianyi/platforms/MLU_590/kandinsky_2_2_composite/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model kandinsky_2_2_composite
```

The 100-prompt GenEval run scored 0.61250 on A100 and MLU590.
