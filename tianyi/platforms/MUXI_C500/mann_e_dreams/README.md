# Mann-E Dreams on MetaX C500

[Mann-E Dreams](https://huggingface.co/mann-e/Mann-E_Dreams) is an SDXL text-to-image model designed for short sampling runs. Its [Diffusers example](https://huggingface.co/mann-e/Mann-E_Dreams#use-it-with-diffusers) uses 8 DPM-Solver++ steps with Karras sigmas, guidance 3 and CLIP skip 1 at 768 × 768.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and run from the repository root. The first run downloads the model components from Hugging Face. The pipeline loads them in FP16 and decodes images in FP32.

```sh
bash tianyi/platforms/MUXI_C500/mann_e_dreams/run.sh \
  --prompt "a cat in a bustling middle eastern city" \
  --seed 42 --output /outputs/mann_e_dreams/cat.png
```

## GenEval

Generate one image for each of the first 100 prompts and score single-object and two-object accuracy on the CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model mann_e_dreams
```

With the same sampling settings, the A100 and C500 runs each scored 0.8000. Both passed 80 of 80 single-object prompts and 12 of 20 two-object prompts.

See [GenEval](../../../../evaluation/geneval/README.md) for the matching A100 run.
