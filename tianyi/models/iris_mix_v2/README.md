# IrisMix v2

[IrisMix v2](https://huggingface.co/natsusakiyomi/IrisMix/tree/f636b59c76fb9c67ce11a89100c17de569875ff0) is an SD 1.5 checkpoint for anime illustrations.
The loader reads the SD 1.5 configuration from [ModelScope](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5).
The author's v2 preset uses DPM++ SDE Karras and guidance 9.5. The first pass
renders at 512 × 512. The second enlarges the latent by 2.5× and denoises it
at strength 0.6. Both passes run 40 steps with CPU noise.

## Inference

Run from the repository root. The launcher downloads the model from Hugging Face.

```sh
bash tianyi/models/iris_mix_v2/run.sh \
  --prompt 'a summer festival at dusk, paper lanterns, anime illustration' --seed 42 --output /outputs/irismix-v2.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.

```sh
python3 evaluation/geneval/evaluate.py --model iris_mix_v2
```
