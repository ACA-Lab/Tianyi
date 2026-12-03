# Z-Image-Turbo-Art

Load the author’s BF16 single-file transformer with the Diffusers Z-Image converter, then attach the Z-Image-Turbo text encoder, VAE, tokenizer and scheduler. The archived run verified all 521 active converted tensors and ran directly on one A100. The benchmark used 1024 × 1024 images, 9 steps, guidance 1 and a CUDA generator. [Model](https://huggingface.co/wikeeyang/Z-Image-Turbo-Art/tree/69e97734d943fc94f0f35c7eb4a4839ab18d8c43) · [Configuration](config.json)

```sh
bash tianyi/models/z_image_turbo_art/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_turbo_art/bench.png
```

GenEval accepted 80/80 single-object images and 16/20 two-object images. Mean category accuracy was **0.9**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model z_image_turbo_art
```
