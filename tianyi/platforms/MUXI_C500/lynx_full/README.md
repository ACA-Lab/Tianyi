# Lynx Full on MetaX C500

ByteDance Lynx Full animates a person from a reference portrait and text.
The shared A100 pipeline uses the Wan 2.1 base, 20 denoising steps, text
guidance 5 and identity guidance 2. It produces 17 frames at 832 × 480 and
16 fps. [Lynx weights](https://huggingface.co/ByteDance/lynx) ·
[Wan 2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers)

Use the shared C500 image. Set `MUXI_RENDER_DEVICES` to two allocated render
nodes in the same XLink group, separated by a comma. For one card with
CPU offload, set `MUXI_RENDER_DEVICE` instead. The first run downloads the
model and face detector weights.

Example inputs · [sample-request.jsonl](../../../models/lynx_full/sample-request.jsonl) · [portrait.jpg](../../../models/lynx_full/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/lynx_full/run.sh \
  --requests /workspace/tianyi/models/lynx_full/sample-request.jsonl
```

Each request line supplies `image`, `prompt`, `seed` and `output`.

The [Lynx identity evaluation](../../../../evaluation/lynx_identity/README.md)
uses both allocated C500 cards. It downloads 15 selected VBench-I2V conditions
and measures ArcFace similarity on frames 0, 8 and 16.

```sh
python3 -m evaluation.lynx_identity.evaluate_MUXIC500
```
