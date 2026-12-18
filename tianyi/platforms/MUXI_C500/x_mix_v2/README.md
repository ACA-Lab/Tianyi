# X-mix V2.0 on MetaX C500

[X-mix V2.0](https://huggingface.co/les-chien/X-mix/tree/6c366cbfe8cb2ad5773d69fb176351d30a75d1a1)
generates illustrations from text. The runner shares the
[A100 configuration](../../../models/x_mix_v2/config.json) and loads the
checkpoint's text encoder and UNet in FP16. Its VAE decodes in FP32.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the checkpoint and SD 1.5 configuration from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/x_mix_v2/run.sh \
  --prompt 'a blue sailboat on a lake' --seed 42 --output /outputs/boat.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and CPU seeds 42–141. The A100 benchmark uses 50 PNDM steps,
guidance 7.5 and an empty negative prompt at 512 × 512.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model x_mix_v2
```
