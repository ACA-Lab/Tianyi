# MIDI-3D on Ascend 910B

[MIDI-3D](https://huggingface.co/VAST-AI/MIDI-3D) takes an RGB image and an instance mask. Use zero for the background and a different positive value for each object.

```bash
bash tianyi/platforms/Ascend_910B/midi_3d/run.sh \
    --image /workspace/tianyi/models/midi_3d/mug.png --mask /workspace/tianyi/models/midi_3d/mug-instances.png \
    --output /outputs/mug.glb
```

Evaluate the fire engine from the [GSO render archive](https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE). Five RGB-D views supply the reference point cloud.

```bash
python3 -m evaluation.midi_gso.evaluate_ascend910b --model midi_3d
```
