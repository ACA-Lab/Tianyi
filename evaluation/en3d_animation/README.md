# En3D SwingDancing export

The fixture is the avatar and SwingDancing sequence distributed with the [En3D human animation demo](https://huggingface.co/dylanebert/En3D-human-animation), released alongside En3D (CVPR 2024). It exercises skeletal motion, skinning, texture, and GLB export in one example.

The archived export contained one mesh, one skin, one animation, and 38 animation channels. The evaluator reads the GLB structure and reports `animation_export_valid=1` when these counts match the reference.

```bash
python3 -m evaluation.en3d_animation.evaluate outputs/en3d/swing_dancing.glb
```

## MetaX C500

Generate the example with the [C500 inference launcher](../../tianyi/platforms/MUXI_C500/en3d_animation/README.md), then check its GLB with the same scorer.

```sh
python3 -m evaluation.en3d_animation.evaluate_MUXIC500 outputs/en3d/swing_dancing.glb
```
