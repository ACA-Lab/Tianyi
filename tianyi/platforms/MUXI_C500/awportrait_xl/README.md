# AWPortrait XL v1.1 on MetaX C500

[AWPortrait XL](https://huggingface.co/awplanet/AWPortraitXL/tree/48bef88a7bfa7d318747f5194b8296128e864aef)
is an SDXL checkpoint for portraits and fashion photography. This entry uses
the author's DPM++ 2M Karras preset with 30 steps, guidance 3 and a
768 × 1152 canvas. The pipeline runs in FP16 and decodes with an FP32 VAE.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. The first run
downloads the checkpoint and SDXL configuration from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/awportrait_xl/run.sh \
  --prompt 'A studio portrait, soft side lighting' --seed 42 --output /outputs/portrait.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and CPU seeds 42–141. The A100 reference for this preset is
**0.84375**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model awportrait_xl
```
