# Xynon Experimental12b on MetaX C500

Experimental12b is a Stable Diffusion checkpoint for generating images from
text. The [A100 loader](../../../models/xynon_experimental12b/infer.py)
downloads the [original checkpoint](https://huggingface.co/Xynon/models-moved/blob/727433b700966a42d5cb8681a11f326d38db5eff/experimentals/experimental12b.safetensors)
and the SD 1.5 configuration on first use. Both platforms run the text encoder
and U-Net in FP16 and decode the image with the embedded VAE in FP32.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card. The runner generates a
512 × 512 image with 50 PNDM steps and guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/xynon_experimental12b/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The [GenEval evaluator](../../../../evaluation/geneval/README.md) uses the
first 100 prompts with CPU seeds 42–141 and an empty negative prompt.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xynon_experimental12b
```
