# MIDI-3D on MLU590

[MIDI-3D](https://github.com/VAST-AI-Research/MIDI-3D) reconstructs a GLB scene from an RGB image and an instance mask. Each positive integer in the mask identifies one object. Zero marks the background.

## Inference

The first run downloads the [checkpoint](https://huggingface.co/VAST-AI/MIDI-3D) from Hugging Face. Inference uses BF16, 50 rectified flow steps and guidance 7.

Example inputs · [mug-instances.png](../../../models/midi_3d/mug-instances.png) · [mug.png](../../../models/midi_3d/mug.png)

```sh
bash tianyi/platforms/MLU_590/midi_3d/run.sh \
  --image /workspace/tianyi/models/midi_3d/mug.png \
  --mask /workspace/tianyi/models/midi_3d/mug-instances.png --seed 44 \
  --output /outputs/scene.glb
```

## Evaluation

```sh
python3 evaluation/midi_gso/evaluate_MLU590.py --model midi_3d
```

The evaluation downloads the GSO renderings and reconstructs the fire engine from one image. Five depth views supply the reference point cloud. After centering, scaling and PCA alignment, the sum of the two nearest-neighbor RMSEs was 0.286987 on MLU590 and 0.281269 on A100.

The mesh and `metrics.json` are saved in `outputs/midi_3d/gso-mlu590/`. Use `--score-only` to rescore the mesh.
