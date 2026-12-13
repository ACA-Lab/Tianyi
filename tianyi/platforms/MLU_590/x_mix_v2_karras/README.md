# X-mix V2.0 Karras on MLU590

[X-mix V2.0](https://huggingface.co/les-chien/X-mix) is an SD 1.5 illustration checkpoint. The [shared A100 settings](../../../models/x_mix_v2_karras/config.json) use 20 DPM++ SDE Karras steps at 512 × 512 and 20 more after a 2× latent resize. The OrangeMix VAE decodes the result at 1024 × 1024.

## Inference

Run from the repository root. The first run downloads the checkpoint and VAE from Hugging Face.
CLIP, the UNet and the VAE run on MLU590. Both platforms draw noise and resize the latent on the CPU.

```sh
bash tianyi/platforms/MLU_590/x_mix_v2_karras/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts unchanged, seeds 42–141 and an empty negative prompt. Both passes use CFG 5, eta 0.67 and the penultimate CLIP layer.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model x_mix_v2_karras
```
