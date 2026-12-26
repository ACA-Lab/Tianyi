# CounterfeitXL on MLU590

CounterfeitXL is an SDXL checkpoint for anime-style image generation. This entry loads the published Diffusers components in FP16 and uses the A100 GenEval settings of 512 × 512, 50 Euler steps, guidance 7.5, and a CPU random generator. [Checkpoint](https://huggingface.co/gsdf/CounterfeitXL/tree/4708675873bd09833aabc3fd4cb2de5fcd1726ac)

## Inference

```sh
tianyi/platforms/MLU_590/counterfeit_xl/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model counterfeit_xl
```
