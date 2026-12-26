# CoInteract on MetaX C500

CoInteract generates a clip of a person speaking while interacting with a
product. The launcher uses the same BF16 Wan2.2-S2V pipeline, CPU offload and
[CoInteract checkpoint](https://huggingface.co/georgexin/cointeract/tree/704dd2483387ae977828b3a04670fd641d79293d)
as A100. The shared demo settings generate 16 frames at 480 × 832 with eight
steps, guidance 7.0 and seed 0 for the first clip.

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated card. The CSV follows the
[author demo format](https://github.com/luoxyhappy/CoInteract/tree/8858e65e93d68f59c1bbb384720e4ff250b1b978/examples/demos).

Example input · [cointeract-example](../../../models/cointeract/cointeract-example/)

```bash
tianyi/platforms/MUXI_C500/cointeract/run.sh \
  --csv /workspace/tianyi/models/cointeract/cointeract-example/demo.csv \
  --data-dir /workspace/tianyi/models/cointeract/cointeract-example
```

## Evaluation

The [VBench demo evaluation](../../../../evaluation/cointeract_vbench/README.md)
downloads the first author example and scores the generated video.

To score a saved clip, put `000.mp4` in `outputs/cointeract/vbench-muxic500/`
and pass `--score-only`.

```sh
python3 -m evaluation.cointeract_vbench.evaluate_MUXIC500
```
