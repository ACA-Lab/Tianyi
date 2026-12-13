# Proteus v0.3 on MLU590

[Proteus v0.3](https://huggingface.co/dataautogpt3/ProteusV0.3/tree/915e423763ae349867d2f5b74a0ee750535e3fd2) is an SDXL text-to-image model.
This run follows the author's Diffusers example and decodes images with a
[separate FP16 VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd).

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads both checkpoints from Hugging Face.
The [shared configuration](../../../models/proteus_v0_3_author/config.json) sets the author's negative prompt,
20 KDPM2 ancestral steps and guidance 7 at 1024 × 1024.

```sh
bash tianyi/platforms/MLU_590/proteus_v0_3_author/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts.
Both platforms use a CPU random generator with seeds 42–141 for the initial
latents and the noise drawn during sampling.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model proteus_v0_3_author
```
