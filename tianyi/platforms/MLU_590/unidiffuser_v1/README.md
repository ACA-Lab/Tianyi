# UniDiffuser v1 on MLU590

UniDiffuser is a joint image and text diffusion model. The launcher uses text-to-image mode with the original FP16 weights and Diffusers' UniDiffuser components. It generates 512 × 512 images with 50 third-order DPM-Solver++ steps, guidance 7.5, and a seeded CPU generator. [Model release](https://huggingface.co/thu-ml/unidiffuser-v1/tree/c70d4103763c0852ede8b83d9c5893e9846be7a2)

## Inference

The shared image downloads the pinned checkpoint files on first use.

```sh
bash tianyi/platforms/MLU_590/unidiffuser_v1/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/unidiffuser_v1/bench.png
```

## Evaluation

GenEval generates images for the first 100 prompts on MLU590 and scores them on CPU. The archived run scored **0.66875**, with 71/80 single-object and 9/20 two-object images correct.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model unidiffuser_v1
```
