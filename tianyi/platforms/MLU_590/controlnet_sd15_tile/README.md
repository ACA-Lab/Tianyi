# ControlNet 1.1 Tile on MLU590

[ControlNet 1.1 Tile](https://huggingface.co/lllyasviel/control_v11f1e_sd15_tile/tree/3f877705c37010b7221c3d10743307d6b5b6efac) restores detail by feeding the same resized RGB image to the SD 1.5 image and ControlNet inputs. The shorter edge is 1024 pixels and both dimensions round to the nearest multiple of 64. It runs 32 PNDM steps at guidance 7.5.

## Inference

Run from the repository root. The launcher downloads the weights on first use.

Example input · [castle.jpg](../../../models/controlnet_sd15_tile/castle.jpg)

```bash
tianyi/platforms/MLU_590/controlnet_sd15_tile/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_tile/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/controlnet_sd15_tile/edit.png
```

## ImgEdit evaluation

The evaluator downloads the [ImgEdit benchmark and Judge](../../../../evaluation/imgedit/README.md), generates 50 edits and scores each one against its source. The reference and control inputs use identical pixels and the same CPU seed on both platforms.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model controlnet_sd15_tile
```

The normalized Judge score was **0.540** on MLU590 and **0.532** on A100.
See `outputs/controlnet_sd15_tile/imgedit50-mlu590/metrics.json` for the aggregate and `raw_scores.jsonl` in the same directory for individual ratings.
