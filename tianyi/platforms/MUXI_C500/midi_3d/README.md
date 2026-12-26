# MIDI-3D on MetaX C500

MIDI-3D reconstructs a 3D scene from an RGB image and a label mask.
Zero marks the background and each positive value identifies an
object. The shared inference uses the published BF16 checkpoint
and 50 sampling steps.
[Checkpoint](https://huggingface.co/VAST-AI/MIDI-3D/tree/194c4af7479412b28ac5d20bf2467e3c30054150)

Run from the repository root with the shared C500 image and an
allocated render node.

Example inputs · [mug-instances.png](../../../models/midi_3d/mug-instances.png) · [mug.png](../../../models/midi_3d/mug.png)

```sh
tianyi/platforms/MUXI_C500/midi_3d/run.sh \
  --image /workspace/tianyi/models/midi_3d/mug.png \
  --mask /workspace/tianyi/models/midi_3d/mug-instances.png --seed 44 \
  --output /outputs/scene.glb
```

The GSO evaluation reconstructs a single object and compares the
result to the reference cloud after centering, scaling and PCA alignment.

```sh
python3 -m evaluation.midi_gso.evaluate_MUXIC500
```

[Evaluation](../../../../evaluation/midi_gso/README.md)
