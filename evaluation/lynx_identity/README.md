# Lynx Full identity preservation

The evaluation uses 15 VBench-I2V conditions from the single-human category. It follows the original subset in source order, selecting adult-labeled prompts with a detectable face. Positions 0–1 use one A100 with CPU offload. Positions 2–14 use two A100s.

```bash
GPU_ID=0,1 python3 -m evaluation.lynx_identity.evaluate
```

The score averages ArcFace cosine similarity on frames 0, 8, and 16 for each clip, then averages the clip means. Missing faces score zero. The archived run scored **0.7567184233003191** with detections on all 45 scored frames. It measures identity preservation on the selected clips. Training overlap is unknown.

[VBench-I2V](https://github.com/Vchitect/VBench) · [Lynx weights](https://huggingface.co/ByteDance/lynx)

## MetaX C500

Set `MUXI_RENDER_DEVICES` to two allocated C500 render nodes in the same
XLink group. The first two fixtures use one card with CPU offload. The other
13 use both cards. The evaluator uses the same 15 reference portraits and
seeds as A100. With the CPU ArcFace scorer, C500 scored **0.74551** and
the original A100 videos scored **0.75671**.
[Inference setup](../../tianyi/platforms/MUXI_C500/lynx_full/README.md)

```sh
python3 -m evaluation.lynx_identity.evaluate_MUXIC500
```
