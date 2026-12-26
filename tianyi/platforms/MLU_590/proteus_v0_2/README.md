# Proteus v0.2 on MLU590

[Proteus v0.2](https://huggingface.co/dataautogpt3/ProteusV0.2/tree/4437fb7de964a3b4f323aaa73d1c4c73d064b0cb)
is an SDXL text-to-image model. The author's example uses a
[separate FP16 VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd)
to decode the image. The A100 and MLU launchers load the same two checkpoints.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face. The
[sampling settings](../../../models/proteus_v0_2/config.json) use the author's
negative prompt, 50 KDPM2 ancestral steps and guidance 7.5 at 1024 × 1024.

```sh
bash tianyi/platforms/MLU_590/proteus_v0_2/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The MLU launcher follows the A100 Philox sequence for
the initial latents and the scheduler draws. FP16 rounding can differ.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model proteus_v0_2
```
