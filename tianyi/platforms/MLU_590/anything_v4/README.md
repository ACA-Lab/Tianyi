# Anything v4.0 on MLU590

[Anything v4.0](https://huggingface.co/xyn-ai/anything-v4.0/tree/2762eec42d63d5c7bc54d57cf30b631319729231) is an SD 1.5 checkpoint for anime illustrations.
The [A100 loader](../../../models/anything_v4/infer.py) reads the text encoder, UNet
and VAE from `anything-v4.0-pruned.safetensors`.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the weights from Hugging Face.
For the author's character preset, the sampler runs 20 DPM++ 2M Karras steps at guidance 7. The bundled VAE decodes in FP32.

```sh
bash tianyi/platforms/MLU_590/anything_v4/run.sh \
  --prompt 'a traveler reading a map, mountains in the distance, anime illustration' --seed 42 --output /outputs/anything-v4.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one 512 × 512 image per prompt.
The first 100 prompts use CPU seeds 42–141. The detector scores the images on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model anything_v4
```
