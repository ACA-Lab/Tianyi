# Segmind Vega on MetaX C500

Segmind Vega is a compact SDXL text-to-image model. C500 reuses the A100 pipeline and its published FP16 components, including the VAE. Both platforms use 512 × 512 output, 50 Euler steps, guidance 7.5, and a seeded CPU generator. [Published model](https://huggingface.co/segmind/Segmind-Vega/tree/7714c4363e5856ff974a4f4b068e8691f26d0b40)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned model from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/segmind_vega/run.sh \
  --prompt 'a photograph of a tram crossing a stone bridge' --seed 42 --output /outputs/tram.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.58750** on C500 and **0.60625** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model segmind_vega
```
