# Nucleus-Image on MetaX C500

[Nucleus-Image](https://huggingface.co/NucleusAI/Nucleus-Image) generates images from text with a Qwen3-VL encoder and a mixture-of-experts transformer. The C500 runner reuses the [A100 pipeline and sampling settings](../../../models/nucleus_image/config.json). It keeps separate text caches for the positive and negative prompts and clears them after each image.

## Inference

Build the shared image from the repository root and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The first run downloads the BF16 model from Hugging Face. Model CPU offload keeps one component on the card at a time.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/nucleus_image/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The example saves a 1024 × 1024 image to `outputs/bench.png` using 50 flow-matching Euler steps and guidance 4.

## Evaluation

[GenEval](../../../../evaluation/geneval/) generates one image for each of the first 100 prompts with seeds 42 through 141. It scores object counts on CPU and averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nucleus_image
```
