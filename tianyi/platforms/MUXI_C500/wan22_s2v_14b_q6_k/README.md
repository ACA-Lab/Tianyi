# Wan2.2 S2V 14B Q6_K on MetaX C500

Wan2.2 S2V animates a portrait from a speech clip. The shared A100
workflow uses the Q6_K checkpoint and 40 UniPC steps to generate a
silent video of 77 frames at 832 × 480 and 16 fps.
[Model weights](https://huggingface.co/QuantStack/Wan2.2-S2V-14B-GGUF/tree/f3e3bb574e18741431bc6ba84892f06286c29328) ·
[Workflow](../../../models/wan22_s2v_14b_q6_k/workflow.json)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example inputs · [portrait.jpg](../../../models/wan22_s2v_14b_q6_k/portrait.jpg) · [sample-speech.wav](../../../models/wan22_s2v_14b_q6_k/sample-speech.wav)

```sh
tianyi/platforms/MUXI_C500/wan22_s2v_14b_q6_k/run.sh \
  --image /workspace/tianyi/models/wan22_s2v_14b_q6_k/portrait.jpg \
  --audio /workspace/tianyi/models/wan22_s2v_14b_q6_k/sample-speech.wav --seed 42 \
  --output /outputs/portrait.mp4
```

[SyncNet evaluation](../../../../evaluation/wan_s2v_syncnet/README.md)
uses the same 15 LibriSpeech clips and portrait as A100. It scores
mouth motion against the conditioning speech over the overlapping
interval. A lower mean SyncNet distance indicates closer synchronization.

```sh
python3 -m evaluation.wan_s2v_syncnet.evaluate_MUXIC500
```
