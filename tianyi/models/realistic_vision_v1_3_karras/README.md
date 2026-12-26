# Realistic Vision v1.3 with DPM++ 2M Karras on A100

[Realistic Vision v1.3](https://huggingface.co/SG161222/Realistic_Vision_V1.3/tree/ccab6f93ea53608f383a3c6728d73ba3e86e8c99)
is a Stable Diffusion 1.5 model for photographic images. The first pass
uses 25 DPM++ 2M Karras steps at 512 × 512 with guidance 7.

## Inference

Use the [A100 image](../../../dockerfiles/README.md) and run from the repository root.
The first run downloads the original safetensors checkpoint from Hugging Face.

```sh
bash tianyi/models/realistic_vision_v1_3_karras/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [workflow](workflow.json) doubles the latent resolution and uses the same step
count at denoising strength 0.35. Both passes use the second negative
prompt from the model card. The final PNG is 1024 × 1024.

## Evaluation

```sh
python3 evaluation/geneval/evaluate.py --model realistic_vision_v1_3_karras
```

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The score averages single-object and two-object accuracy.
