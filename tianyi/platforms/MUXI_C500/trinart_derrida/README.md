# TrinArt Derrida Characters v2 on MetaX C500

TrinArt Derrida Characters v2 generates anime-style characters from text.
The C500 runner uses the same published checkpoint and bundled FP16 VAE as
A100, with 50 PNDM steps, guidance 7.5, and CPU-seeded noise at 512 × 512.
[Model weights](https://huggingface.co/naclbit/trinart_derrida_characters_v2_stable_diffusion/tree/8be0b8a638c17ed3820e5026928c26fa0d75f85e)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md).

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
bash tianyi/platforms/MUXI_C500/trinart_derrida/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model trinart_derrida
```

The shared GPU [GenEval scorer](../../../../evaluation/geneval/README.md)
gave **0.58125** to the 100 archived C500 images and **0.60625** to the
100 A100 images.
