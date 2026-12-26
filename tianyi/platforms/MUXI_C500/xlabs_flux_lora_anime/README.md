# XLabs Anime LoRA on MetaX C500

[XLabs Anime](https://huggingface.co/XLabs-AI/flux-lora-collection) adds anime
styling to FLUX.1-dev. The native XLabs sampler appends `, anime` to the
prompt and loads `anime_lora.safetensors` at strength 0.9.

## Inference

Follow the [C500 setup](../README.md#setup) and copy the shared
[A100 noise table](../pyramid_flow_sd3/README.md#inference) to
`outputs/a100-trig.npz`. The launcher downloads the BF16 base model from
ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/xlabs_flux_lora_anime/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

The [preset](config.json) generates 1024 × 1024 images in 25 steps with
guidance 4. Classifier-free guidance starts at step index 5 with scale 3.5.

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#xlabs-flux-anime-lora-on-c500)
uses the first 100 prompts and seeds 42–141. The CPU detector scores the
single-object and two-object groups and reports their mean accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_lora_anime
```
