# Wan2.2 S2V 14B Q6_K

Example inputs · [portrait.jpg](portrait.jpg) · [sample-speech.wav](sample-speech.wav)

```sh
tianyi/models/wan22_s2v_14b_q6_k/run.sh --image /workspace/tianyi/models/wan22_s2v_14b_q6_k/portrait.jpg \
  --audio /workspace/tianyi/models/wan22_s2v_14b_q6_k/sample-speech.wav --seed 42 --output /outputs/portrait.mp4
```

The [Q6_K checkpoint](https://huggingface.co/QuantStack/Wan2.2-S2V-14B-GGUF) generates 77 frames at 832 × 480 and 16 fps with 40 UniPC steps. The original video is silent.

```sh
python3 evaluation/wan_s2v_syncnet/evaluate.py --output-dir outputs/wan22_s2v_14b_q6_k
```

The archived run averaged **8.561970** SyncNet distance across 15 pairs. Lower is better. The evaluation compares the exact conditioning speech with the generated mouth motion over their shared interval. [Dataset and scoring](../../../evaluation/wan_s2v_syncnet/README.md)
