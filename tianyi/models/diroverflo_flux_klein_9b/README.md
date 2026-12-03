# Diroverflo FLUX.2 Klein 9B LoRA

Load the publisher’s v2 LoRA on FLUX.2 Klein Base 9B in FP16 and enable model CPU offload. The archived run used unmodified GenEval prompts. Accept the base model terms on Hugging Face before the first download. The archived run used 512 × 512 images, 50 steps, guidance 7.5 and a CPU generator. [Adapter](https://huggingface.co/diroverflo/FLux_Klein_9B_NSFW/tree/09def2b28f05592b00abc75f4846e23938d4483f) · [Base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3) · [Configuration](config.json)

```sh
bash tianyi/models/diroverflo_flux_klein_9b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/diroverflo_flux_klein_9b/bench.png
```

GenEval accepted 79/80 single-object images and 20/20 two-object images. Mean category accuracy was **0.99375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model diroverflo_flux_klein_9b
```
