# FLUX Voice Crown Necklace LoRA

Apply the Voice Crown Necklace LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/openfree/voice-crown-necklace/tree/01a787a6ad1c8ada6ac1653fda9007323ece6270) · [Sampling settings](config.json)

```sh
bash tianyi/models/openfree_flux_voice_crown_necklace/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openfree_flux_voice_crown_necklace/bench.png
```

GenEval accepted 76/80 single-object images and 12/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.775**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model openfree_flux_voice_crown_necklace
```
