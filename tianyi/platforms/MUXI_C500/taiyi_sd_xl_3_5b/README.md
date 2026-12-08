# Taiyi Stable Diffusion XL 3.5B on MetaX C500

Taiyi SDXL is a text-to-image model that accepts Chinese and English prompts. The C500 runner downloads the same released Diffusers checkpoint and uses the same inference settings as the A100 runner. [Hugging Face model](https://huggingface.co/IDEA-CCNL/Taiyi-Stable-Diffusion-XL-3.5B/tree/8ccffafc8b146b2edd3a9c18c3943b646234f1ab) · [Generation settings](../../../models/taiyi_sd_xl_3_5b/config.json)

Build the shared image and set `MUXI_RENDER_DEVICE` to your allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/taiyi_sd_xl_3_5b/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/taiyi_sd_xl_3_5b/bench.png
```

Both platforms evaluate the same 100 GenEval prompts at 512 × 512 with 50 Euler steps, guidance 7.5 and CPU seeds 42–141. The archived GenEval scores were **0.34375** on C500 and **0.33125** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model taiyi_sd_xl_3_5b
```
