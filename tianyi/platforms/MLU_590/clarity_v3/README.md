# Clarity v3 on MLU590

[Clarity v3](https://huggingface.co/nDimensional/Clarity/tree/1c005d5ae78d672074765f3ed5a69fa3cc42821d) is an SD 1.5 checkpoint for photorealistic images.
The [A100 loader](../../../models/clarity_v3/infer.py) reads the text encoder and UNet
from `Clarity_v3.safetensors`.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the weights from Hugging Face.
The runner uses the author's negative prompt and the recommended [SD VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original/tree/629b3ad3030ce36e15e70c5db7d91df0d60c627f). It runs 50 PNDM steps at guidance 7.5 and decodes in FP32.

```sh
bash tianyi/platforms/MLU_590/clarity_v3/run.sh \
  --prompt 'a coffee cup on a wooden table, morning light' --seed 42 --output /outputs/clarity-v3.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one 512 × 512 image per prompt.
The first 100 prompts use CPU seeds 42–141. The detector scores the images on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model clarity_v3
```
