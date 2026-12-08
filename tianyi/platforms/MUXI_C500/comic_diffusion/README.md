# Comic Diffusion on MetaX C500

Comic Diffusion is a Stable Diffusion checkpoint for comic-style images.
Both platforms use the published FP16 pipeline with 50 PNDM steps, guidance
7.5, and CPU-seeded noise at 512 × 512.
[Hugging Face weights](https://huggingface.co/ogkalu/Comic-Diffusion/tree/ff684f581ab24e094e2055d9422e9ee076d139a8)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md).
The first run downloads the model from Hugging Face.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
bash tianyi/platforms/MUXI_C500/comic_diffusion/run.sh \
  --prompt "a comic illustration of a bicycle" --seed 42 --output /outputs/bicycle.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model comic_diffusion
```

With the same [GenEval scorer](../../../../evaluation/geneval/README.md), the
first 100 prompts gave scores of **0.600** for the archived C500 images and
**0.5875** for the A100 images.
