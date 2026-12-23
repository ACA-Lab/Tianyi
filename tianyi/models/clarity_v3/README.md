# Clarity v3

[Clarity v3](https://huggingface.co/nDimensional/Clarity/tree/1c005d5ae78d672074765f3ed5a69fa3cc42821d) is an SD 1.5 checkpoint for photorealistic images.
The runner uses the author's negative prompt and the recommended [SD VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original/tree/629b3ad3030ce36e15e70c5db7d91df0d60c627f). It runs 50 PNDM steps at guidance 7.5 and decodes in FP32.

## Inference

Run from the repository root. The launcher downloads the model from Hugging Face.

```sh
bash tianyi/models/clarity_v3/run.sh \
  --prompt 'a coffee cup on a wooden table, morning light' --seed 42 --output /outputs/clarity-v3.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.

```sh
python3 evaluation/geneval/evaluate.py --model clarity_v3
```
