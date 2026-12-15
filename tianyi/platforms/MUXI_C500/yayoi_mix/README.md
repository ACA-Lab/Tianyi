# Yayoi Mix v1 on MetaX C500

Yayoi Mix v1 generates portrait-style images from text.
The first run downloads [Yayoi Mix v1 from Hugging Face](https://huggingface.co/Kotajiro/yayoi_mix/blob/c010d2719c1356172601da27356895619a7d18f9/yayoi_mix_v1.safetensors)
and the [SD 1.5 configuration from ModelScope](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc).

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Run from the repository root.

```bash
bash tianyi/platforms/MUXI_C500/yayoi_mix/run.sh \
  --prompt 'a portrait of a violinist in a concert hall' --seed 42 \
  --output /outputs/yayoi_mix/example.png
```

The [v1 settings](config.json) use 40 DPM++ SDE Karras steps at 512 × 512,
guidance 7 and an empty negative prompt. The text encoder, U-Net and
built-in VAE all run in FP16.

## Evaluation

Run all 553 prompts with [GenEval](../../../../evaluation/geneval/README.md#yayoi-mix-v1).

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model yayoi_mix --full
```

Images and scores go to `outputs/yayoi_mix/geneval553_muxic500/`.
Use `--score-only` to rescore those images.
