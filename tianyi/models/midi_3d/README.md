# MIDI-3D

Generate a GLB scene on one A100 from an RGB image and an instance-label mask. In the mask, zero marks background and each positive value identifies one object. The launcher downloads the released MIDI-3D checkpoint and uses the archived 50-step configuration. [Upstream implementation](https://github.com/VAST-AI-Research/MIDI-3D) · [Checkpoint](https://huggingface.co/VAST-AI/MIDI-3D)

```sh
bash tianyi/models/midi_3d/run.sh \
  --image /workspace/docs/examples/mug.png --mask /workspace/docs/examples/mug-instances.png \
  --seed 44 --output /outputs/scene.glb
```

[Single-object GSO evaluation](../../../evaluation/midi_gso/)
