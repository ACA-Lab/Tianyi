# IrisMix v2 on MLU590

[IrisMix v2](https://huggingface.co/natsusakiyomi/IrisMix/tree/f636b59c76fb9c67ce11a89100c17de569875ff0) is an SD 1.5 checkpoint for anime illustrations.
The [A100 loader](../../../models/iris_mix_v2/infer.py) reads the text encoder, UNet
and VAE from `IrisMix-v2.safetensors`.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the weights from Hugging Face.
The loader reads the SD 1.5 configuration from [ModelScope](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5).
The author's v2 preset uses DPM++ SDE Karras and guidance 9.5. The first pass
renders at 512 × 512. The second enlarges the latent by 2.5× and denoises it
at strength 0.6. Both passes run 40 steps with CPU noise.

```sh
bash tianyi/platforms/MLU_590/iris_mix_v2/run.sh \
  --prompt 'a summer festival at dusk, paper lanterns, anime illustration' --seed 42 --output /outputs/irismix-v2.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one 1280 × 1280 image per prompt.
The first 100 prompts use CPU seeds 42–141. The detector scores the images on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model iris_mix_v2
```
