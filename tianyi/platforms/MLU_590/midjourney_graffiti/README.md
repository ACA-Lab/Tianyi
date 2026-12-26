# Midjourney Graffiti on MLU590

Midjourney Graffiti is a Stable Diffusion model for graffiti-style images. The launcher downloads the pinned Diffusers checkpoint. Both platforms use FP16, 512 × 512 output, 50 PNDM steps, guidance 7.5 and a CPU noise generator. [Model weights](https://huggingface.co/ShadoWxShinigamI/midjourney-graffiti/tree/88e4d3cfa8d8a6c55420bdb4bcf226535f99c5ec)

## Inference

```sh
bash tianyi/platforms/MLU_590/midjourney_graffiti/run.sh --prompt 'a graffiti mural of a bicycle' --seed 42 --output /outputs/midjourney_graffiti/mural.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model midjourney_graffiti
```

The archived GenEval scores over 100 prompts were 0.66875 on MLU590 and 0.64375 on A100.
