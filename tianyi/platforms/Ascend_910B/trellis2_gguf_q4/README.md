# TRELLIS.2 GGUF Q4

Reconstruct a textured GLB from one image on one 910B. The runner fetches the [Q4 weights](https://huggingface.co/ilintar/trellis2-gguf/tree/a57397bd3d351599d9729fc144b3f87c3f87d65b/q4) and runs 12 flow steps at 512 resolution.

```bash
bash tianyi/platforms/Ascend_910B/trellis2_gguf_q4/run.sh \
    --image /workspace/tianyi/models/trellis2_gguf_q4/mug.png --output /outputs/mug.glb
```

The [GSO evaluation](../../../../evaluation/gso_trellis2_gguf/) downloads the registered view and reference mesh, then measures Chamfer-L1 at seed 42.

```bash
python -m evaluation.gso_trellis2_gguf.evaluate_ascend910b
```
