# MIDI-3D GSO geometry diagnostic

The evaluation reconstructs the GSO fire engine from its first RGB view at seed 44. It derives a single-instance mask from the white background and reconstructs the reference cloud from the five frozen depth views and calibrated cameras. The reconstructed cloud is checked against the archived hash. [Google Scanned Objects](https://arxiv.org/abs/2204.11918) · [Frozen fixture](fixture.json)

```sh
bash scripts/run_a100.sh a100-cu124-midi-3d \
  python -m evaluation.midi_gso.evaluate
```

The scorer centers and RMS-normalizes up to 10,000 points per cloud, then tests proper rotations between the PCA bases. It reports the sum of the directed nearest-neighbor RMSEs. The archived dimensionless Chamfer-L2 was **0.2812692413796739**. The fixture measures one object's geometry after alignment. Training overlap is unknown. Add `--score-only` to reuse an existing `scene.glb`.

## MetaX C500

The C500 launcher uses the same checkpoint, fixture and seed with
MetaX's A100-compatible random generator. The same CPU scorer gave
0.28766 on C500 and 0.28127 on A100.
[C500 inference](../../tianyi/platforms/MUXI_C500/midi_3d/README.md)

```sh
python3 -m evaluation.midi_gso.evaluate_MUXIC500
```
