# Mitsua Diffusion One on MLU590

[Mitsua Diffusion One](https://huggingface.co/Mitsua/mitsua-diffusion-one/tree/b20d3b7fcce1d3bf8a209e7c2202ad2d2f21a1cc) is a Stable Diffusion model for text-to-image generation. The launcher downloads the pinned Diffusers files from Hugging Face.

## Inference

The launcher selects PNDM to match the [model index](https://huggingface.co/Mitsua/mitsua-diffusion-one/blob/b20d3b7fcce1d3bf8a209e7c2202ad2d2f21a1cc/model_index.json). The FP16 pipeline runs 50 steps with guidance 7.5 at 512 × 512.

```bash
bash tianyi/platforms/MLU_590/mitsua_diffusion_one/run.sh \
    --prompt 'a blue ceramic mug' --seed 42 --output /outputs/mitsua_diffusion_one/sample.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 55 of 80 single-object images and 3 of 20 two-object images passed. The mean category accuracy was **0.41875** on MLU590 and **0.41875** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model mitsua_diffusion_one
```
