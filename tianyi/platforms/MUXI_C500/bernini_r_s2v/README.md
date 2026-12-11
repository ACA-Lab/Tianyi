# Bernini-R-S2V on MetaX C500

Bernini-R-S2V animates a portrait from a speech clip and an RGBA mask
that selects the speaker. The FP16 workflow generates 81 frames at
720 × 480 and 24 fps using two DPM++ 2M SDE steps on each of the high-
and low-noise models. It loads the
[published checkpoints](https://huggingface.co/rzgar/Bernini-R-S2V/tree/94a67b44b54ed512a8b0eb44ac8ec1f088ea2336)
on first run.

Set `MUXI_RENDER_DEVICE` to the allocated render node, put the inputs in
`outputs/`, and run from the repository root with the
[shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500).

```sh
tianyi/platforms/MUXI_C500/bernini_r_s2v/run.sh \
  --image /outputs/source.jpg --mask /outputs/speaker_mask.png \
  --audio /outputs/speech.wav --seed 42 --output /outputs/bernini.mp4
```

The [demo evaluation](../../../../evaluation/bernini_s2v_vbench/README.md)
recreates the author's portrait, mask and speech input and scores the
generated clip on nine VBench visual dimensions.

```sh
python3 -m evaluation.bernini_s2v_vbench.evaluate_MUXIC500
```
