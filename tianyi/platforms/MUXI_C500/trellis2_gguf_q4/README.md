# TRELLIS.2 GGUF Q4 on MetaX C500

[TRELLIS.2](https://github.com/pwilkin/trellis.cpp) reconstructs a textured
3D mesh from one image. The C500 build uses unfused attention on MACA.
It shares the [A100 runner](../../../models/trellis2_gguf_q4/infer.py),
512 geometry and texture resolutions, 12 flow steps and default seed 42.

## Inference

Set `MUXI_RENDER_DEVICE` to the assigned render node and use the shared C500
image. The first run downloads
the [Q4 weights](https://huggingface.co/ilintar/trellis2-gguf/tree/a57397bd3d351599d9729fc144b3f87c3f87d65b/q4).

Example input · [mug.png](../../../models/trellis2_gguf_q4/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/trellis2_gguf_q4/run.sh \
  --image /workspace/tianyi/models/trellis2_gguf_q4/mug.png \
  --output /outputs/trellis2_q4.glb
```

## Evaluation

The [GSO evaluation](../../../../evaluation/gso_trellis2_gguf/README.md#metax-c500)
measures surface distance to a single registered scan.

```sh
python3 -m evaluation.gso_trellis2_gguf.evaluate_MUXIC500
```
