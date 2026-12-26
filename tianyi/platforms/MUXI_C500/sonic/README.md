# Sonic on MetaX C500

Sonic animates a portrait from a speech recording. The C500 entry uses the
same Sonic, SVD-XT and Whisper-tiny checkpoints as A100. The FP16 video
pipeline runs 25 inference steps at a minimum resolution of 512, then uses
RIFE to produce 25 fps video. [Published weights](https://huggingface.co/LeonJoe13/Sonic/tree/3526dc3646480c0ac3f34cada466a88c4771e462)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE`.
The first run downloads the weights. [C500 setup](../whitebox_cartoonizer/README.md)

Example inputs · [portrait.jpg](../../../models/sonic/portrait.jpg) · [sample-speech.wav](../../../models/sonic/sample-speech.wav)

```sh
bash tianyi/platforms/MUXI_C500/sonic/run.sh \
  --image /workspace/tianyi/models/sonic/portrait.jpg \
  --audio /workspace/tianyi/models/sonic/sample-speech.wav --seed 42 \
  --output /outputs/sonic.mp4
```

## Evaluation

The HDTF evaluator scores audio and video synchronization with Wav2Lip
SyncNet on 100 fixed four-second clips. Each clip uses seed 42 plus its
position in the full HDTF list. Mean Sync-C was **5.26993** on C500 and
**5.22170** on A100. See the [HDTF guide](../../../../evaluation/sonic_hdtf/README.md#metax-c500)
to reuse the A100 inputs or rescore saved videos.

```sh
python3 -m evaluation.sonic_hdtf.evaluate_MUXIC500
```
