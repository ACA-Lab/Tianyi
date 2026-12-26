# El Risitas on MetaX C500

El Risitas is a Stable Diffusion checkpoint for generating images from text. C500 reuses the A100 pipeline, including the published VAE and FP16 weights. Both platforms generate 512 × 512 images with 50 PNDM steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/Fictiverse/ElRisitas/tree/8f6cd5561f256004f016445e41199b6e7b57332c)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/el_risitas/run.sh \
  --prompt 'a portrait of a laughing man' --seed 42 --output /outputs/portrait.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.55000** on C500 and **0.55625** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model el_risitas
```
