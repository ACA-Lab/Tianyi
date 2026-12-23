# Anything v4.0

[Anything v4.0](https://huggingface.co/xyn-ai/anything-v4.0/tree/2762eec42d63d5c7bc54d57cf30b631319729231) is an SD 1.5 checkpoint for anime illustrations.
For the author's character preset, the sampler runs 20 DPM++ 2M Karras steps at guidance 7. The bundled VAE decodes in FP32.

## Inference

Run from the repository root. The launcher downloads the model from Hugging Face.

```sh
bash tianyi/models/anything_v4/run.sh \
  --prompt 'a traveler reading a map, mountains in the distance, anime illustration' --seed 42 --output /outputs/anything-v4.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.

```sh
python3 evaluation/geneval/evaluate.py --model anything_v4
```
