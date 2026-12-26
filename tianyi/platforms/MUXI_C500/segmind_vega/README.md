# Segmind Vega on MetaX C500

Segmind Vega is a compact SDXL text-to-image model. It uses the [A100 configuration](../../../models/segmind_vega/config.json) for 512 × 512 images, 50 Euler steps, guidance 7.5 and a seeded CPU generator. C500 loads the text encoders, UNet and VAE in FP16, then rescales the latents and decodes them in FP32. [Published model](https://huggingface.co/segmind/Segmind-Vega/tree/7714c4363e5856ff974a4f4b068e8691f26d0b40)

## Inference

Follow the [C500 setup](../README.md#setup) to build the shared image and select a render node. The launcher downloads the pinned model from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/segmind_vega/run.sh \
  --prompt 'a photograph of a tram crossing a stone bridge' --seed 42 --output /outputs/tram.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/MUXI_C500.md#segmind-vega-on-c500) with seeds 42–141. The evaluator averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model segmind_vega
```
