# SCAIL-Preview on MetaX C500

[SCAIL-Preview](https://github.com/zai-org/SCAIL) animates a character from
a reference image and a pose video. The C500 runner uses CPU offload to run
the BF16 model on one card. It follows the [A100 sampler](../../../models/scail_preview/infer.py)
with 40 UniPC steps, shift 3 and guidance 5. The output is 896 × 512 or
512 × 896, depending on the reference image.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
[the checkpoint](https://huggingface.co/zai-org/SCAIL-Preview) and caches
the converted weights.

Example input · [scail-example](../../../models/scail_preview/scail-example/)

```sh
bash tianyi/platforms/MUXI_C500/scail_preview/run.sh \
  --condition /workspace/tianyi/models/scail_preview/scail-example \
  --prompt 'A person performs a dance' \
  --seed 42 --output /outputs/dance.mp4
```

## Evaluation

The [X-Dance evaluator](../../../../evaluation/scail_preview_xdance5/README.md)
prepares five reference and pose pairs, generates 65 frames per clip and
scores all five clips with VBench-I2V.

```sh
python3 -m evaluation.scail_preview_xdance5.evaluate_MUXIC500
```
