# Flex.1-alpha-Redux on MLU590

Generate a 1024 × 1024 image from a prompt and a reference photo. The MLU entry uses the shared FLUX.1 inference code with the Cambricon backend, the ComfyUI DEIS sampler, 30 steps, a beta schedule, and guidance 3.5. The launcher exposes one MLU590 to each inference worker.

Build the images as described in the [Docker image guide](../../../../dockerfiles/README.md). Accept the [FLUX.1-dev terms](https://huggingface.co/black-forest-labs/FLUX.1-dev) and set `HF_TOKEN` to download the gated weights. The [model configuration](../../../models/flex_1_alpha_redux/config.json) pins the adapter, FLUX.1-dev, VAE, text encoder and SigLIP2 revisions. Downloads use the Hugging Face cache under `HF_HOME`.

From the repository root, place a reference photo at `outputs/reference.jpg` and run:

```bash
MLU_CARD=0 bash tianyi/platforms/MLU_590/flex_1_alpha_redux/run.sh \
  --image /outputs/reference.jpg --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/flex-redux.png
```

The inference entry also accepts `--requests` with one JSON object per line. Each request contains `image`, `prompt`, `seed` and `output`. Run the GenEval image-conditioned subset with:

~~~sh
python3 evaluation/geneval/evaluate_MLU590.py --model flex_1_alpha_redux
~~~
