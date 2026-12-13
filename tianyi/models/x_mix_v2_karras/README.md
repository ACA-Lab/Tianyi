# X-mix V2.0 Karras

[X-mix V2.0](https://huggingface.co/les-chien/X-mix/tree/6c366cbfe8cb2ad5773d69fb176351d30a75d1a1) is an SD 1.5 illustration checkpoint. This entry follows the author's 512 × 512 DPM++ SDE Karras example. The second pass doubles the latent resolution and denoises for 20 steps at strength 0.55. The final image is 1024 × 1024.

## Inference

Run from the repository root. The first run downloads the checkpoint and [OrangeMix VAE](https://huggingface.co/WarriorMama777/OrangeMixs/blob/ec9df50045e9687fd7ea8116db84c4ad5c4a4358/VAEs/readme_VAEs.md) from Hugging Face. The VAE is the author's recommended NAI file under a different name.

```sh
bash tianyi/models/x_mix_v2_karras/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141 and an empty negative prompt. Both platforms use CFG 5, eta 0.67 and the penultimate CLIP layer.

```sh
python3 evaluation/geneval/evaluate.py --model x_mix_v2_karras
```
