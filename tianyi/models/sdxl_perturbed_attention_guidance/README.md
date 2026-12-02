# SDXL Perturbed Attention Guidance

Generate an image on one A100.

```sh
bash tianyi/models/sdxl_perturbed_attention_guidance/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/sdxl_perturbed_attention_guidance/bench.png
```

The model supplies its own Perturbed Attention Guidance implementation for SDXL 1.0. The run enabled PAG in the UNet mid-block at scale 3, used 25 steps, classifier-free guidance 4 and the native 1024 × 1024 resolution. It used a CUDA random generator, FP16 inference and full FP32 VAE decoding. [Author pipeline](https://huggingface.co/multimodalart/sdxl_perturbed_attention_guidance/blob/5c21c5cec8df3de648cc8699a4a4d837a8409c77/pipeline.py) · [Base model](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model sdxl_perturbed_attention_guidance
```

The archived run split the prompts into two groups of 50. The detector marked 78/80 single-object and 13/20 two-object images correct. The mean category accuracy is **0.8125**. [GenEval protocol](../../../evaluation/geneval/README.md)
