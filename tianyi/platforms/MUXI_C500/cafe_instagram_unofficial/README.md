# Cafe Instagram Unofficial on MetaX C500

Cafe Instagram Unofficial is a Stable Diffusion checkpoint for text-to-image
generation. Both platforms use the bundled VAE in FP16 with 50 PNDM steps,
guidance 7.5, and CPU-seeded noise at 512 × 512. The first run downloads the
[published checkpoint](https://huggingface.co/NoCrypt/cafe-instagram-unofficial/tree/4454119a6414324eb84841e9ea7257c298c286e6).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md).

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
bash tianyi/platforms/MUXI_C500/cafe_instagram_unofficial/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cafe_instagram_unofficial
```

The [GenEval evaluation](../../../../evaluation/geneval/README.md) uses the
first 100 public prompts. With the same scorer, the archived C500 images
scored **0.575** and the A100 images scored **0.600**.
