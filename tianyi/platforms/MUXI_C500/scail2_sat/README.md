# SCAIL-2 SAT on MetaX C500

SCAIL-2 applies the pose sequence from a driving video to a reference
image. It runs the [published SAT checkpoint](https://huggingface.co/zai-org/SCAIL-2)
in BF16 across two C500 cards and downloads the model on first use.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICES` to the two allocated render nodes, separated
by a comma. The condition directory contains `ref.png`, `ref_mask.png`,
`rendered_v2.mp4` and `rendered_mask_v2.mp4`. From the repository root, run

Example input · [scail2-example](../../../models/scail2_sat/scail2-example/)

```sh
tianyi/platforms/MUXI_C500/scail2_sat/run.sh \
  --prompt 'A person performs a dance' \
  --condition /workspace/tianyi/models/scail2_sat/scail2-example --seed 42 \
  --output /outputs/dance.mp4
```

## Evaluation

The [X-Dance evaluation](../../../../evaluation/scail2_sat_xdance/README.md)
prepares the conditions for 15 fixed samples and scores the generated videos.

```sh
python3 -m evaluation.scail2_sat_xdance.evaluate_MUXIC500
```
