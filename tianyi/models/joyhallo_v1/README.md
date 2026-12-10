# JoyHallo-v1

JoyHallo animates a portrait from Mandarin speech. The launcher downloads the
author checkpoint and runs FP16 on one A100. It uses the model configuration
for 512 × 512 output, 40 DDIM steps and CFG 3.5. The author inference loop
sets seed 42. Face and audio preprocessing run on CPU. The launcher reads the
public Stable Diffusion v1.5 UNet configuration and loads all learned UNet
parameters from the JoyHallo checkpoint.

[Author code and examples](https://github.com/jdh-algo/JoyHallo/tree/dbbe5b2db754ff1e707bdde3fc41a23b585aea17) · [Checkpoint](https://huggingface.co/jdh-algo/JoyHallo-v1/tree/098012a25cebbae69c9adcbf2931830c0be78024)

Example inputs · [portrait.jpg](portrait.jpg) · [mandarin-speech.wav](mandarin-speech.wav)

```sh
bash tianyi/models/joyhallo_v1/run.sh --image /workspace/tianyi/models/joyhallo_v1/portrait.jpg \
    --audio /workspace/tianyi/models/joyhallo_v1/mandarin-speech.wav --output /outputs/talking.mp4
python3 -m evaluation.joyhallo_syncnet.evaluate
```

The archived evaluation uses the 2024 author's pair `1.jpg` and `0.wav` to
measure lip synchronization over all 422 frames at 25 fps. LatentSync SyncNet
scores the losslessly remuxed video against the original unshifted audio.
The recorded confidence is **7.320301**, with an offset of **−1 frame**.
The score describes this single author example.
[LatentSync scorer](https://github.com/bytedance/LatentSync/blob/5289c629cd23b4b3dffaebf805e0e012ea90ed23/eval/eval_sync_conf.py)
