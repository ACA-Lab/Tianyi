# Anything v3.0 on MLU590

Anything v3.0 is a Stable Diffusion checkpoint for anime-style images. The GenEval run uses the published Diffusers snapshot in FP16 at 512 × 512, with 20 PNDM steps and guidance 7.5. [Checkpoint](https://huggingface.co/admruul/anything-v3.0/tree/6ee5f26c14519bfe3d75e42694ed9e777b7ad7e1)

## Inference

```sh
tianyi/platforms/MLU_590/anything_v3/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model anything_v3
```

On the same 100 GenEval prompts, MLU590 scored 0.63125 and A100 scored 0.60625.
