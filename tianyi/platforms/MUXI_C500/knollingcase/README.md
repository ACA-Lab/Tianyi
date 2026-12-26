# Knollingcase on MetaX C500

Knollingcase is a Stable Diffusion checkpoint for generating neatly arranged objects from text. C500 shares the A100 inference entry point, using the original FP16 weights, 512 × 512 pixels, 50 PNDM steps, guidance 7.5, and a CPU generator. [Knollingcase weights](https://huggingface.co/Aybeeceedee/knollingcase/tree/4b09f89753c1dcf0fbe1d47d53b68a54388a9bc0)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Inference downloads the checkpoint into the Hugging Face cache. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/knollingcase/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Both platforms scored **0.73125** on the same 100 GenEval prompts. Each correctly classified 77 of 80 single-object images and 10 of 20 two-object images. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model knollingcase
```
