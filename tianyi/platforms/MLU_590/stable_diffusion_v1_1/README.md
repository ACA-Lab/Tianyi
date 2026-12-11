# Stable Diffusion v1.1 on MLU590

Stable Diffusion v1.1 is the first CompVis Stable Diffusion checkpoint. The MLU590 entry downloads the pinned Hugging Face model and uses the A100 GenEval settings of 512 × 512, 25 PNDM steps and guidance 7.5. It uses a Philox approximation for the seeded CUDA initial noise. [Model release](https://huggingface.co/CompVis/stable-diffusion-v1-1/tree/574555a657f0c8d6e970a02c7e095e9d4220dcbf)

## Inference

```sh
tianyi/platforms/MLU_590/stable_diffusion_v1_1/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model stable_diffusion_v1_1
```

GenEval scored 0.63750 on A100 and 0.61250 on MLU590 across 100 prompts.
