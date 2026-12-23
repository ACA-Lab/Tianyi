# Proteus v0.4 on A100

[Proteus v0.4](https://huggingface.co/dataautogpt3/ProteusV0.4/tree/0dfa4101db540e7a4b2b6ba6f87d8d7219e84513) is an SDXL fine-tune for text-to-image generation.
The [author's preset](config.json) uses 20 KDPM2 ancestral steps, guidance 4
and the [FP16 VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd) at 1024 × 1024.

## Inference

The first run downloads the weights from Hugging Face.

```sh
bash tianyi/models/proteus_v0_4/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The score averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate.py --model proteus_v0_4
```
