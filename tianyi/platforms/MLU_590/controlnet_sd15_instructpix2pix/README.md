# ControlNet 1.1 InstructPix2Pix on MLU590

[ControlNet 1.1 InstructPix2Pix](https://huggingface.co/lllyasviel/control_v11e_sd15_ip2p/tree/1fed6ebb905c61929a60514830eb05b039969d6d) uses an RGB image and a text instruction to guide Stable Diffusion 1.5. It resizes the source to 512 × 512 and runs 30 UniPC steps at guidance 7.5 with ControlNet scale 1.

## Inference

Run from the repository root. The launcher downloads the weights on first use.

Example input · [castle.jpg](../../../models/controlnet_sd15_instructpix2pix/castle.jpg)

```bash
tianyi/platforms/MLU_590/controlnet_sd15_instructpix2pix/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_instructpix2pix/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/controlnet_sd15_instructpix2pix/edit.png
```

## ImgEdit evaluation

The evaluator downloads the [ImgEdit benchmark and Judge](../../../../evaluation/imgedit/README.md), generates 50 edits and scores each one against its source. The original image serves as the control input.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model controlnet_sd15_instructpix2pix
```

The normalized Judge score was **0.494** on MLU590 and **0.486** on A100.
See `outputs/controlnet_sd15_instructpix2pix/imgedit50-mlu590/metrics.json` for the aggregate and `raw_scores.jsonl` in the same directory for individual ratings.
