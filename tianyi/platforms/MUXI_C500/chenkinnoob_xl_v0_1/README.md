# ChenkinNoob XL v0.1 on MetaX C500

ChenkinNoob XL v0.1 is an SDXL text-to-image model. The C500 runner uses the
[A100 configuration](../../../models/chenkinnoob_xl_v0_1/config.json) and downloads
the [published Diffusers components](https://huggingface.co/ChenkinLab/ChenkinNoob-XL-V0.1/tree/865a3563e23e42eff1fbb766d553ef9f4fb631a0/diffuser)
on first use.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The FP16 pipeline
generates one 512 × 512 image with 50 Euler steps, guidance 7.5 and an
empty negative prompt.

```sh
bash tianyi/platforms/MUXI_C500/chenkinnoob_xl_v0_1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with CPU seeds 42–141. Mean category accuracy was **0.15625** on C500
and **0.1625** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chenkinnoob_xl_v0_1
```
