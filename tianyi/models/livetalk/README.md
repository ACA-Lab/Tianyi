# LiveTalk 1.3B

Generate an 81-frame talking portrait at 512 × 512 and 16 fps on one A100.
The launcher fetches the pinned LiveTalk and OmniAvatar code, applies the six
publisher patches, and downloads the LiveTalk, Wan 2.1 and Wav2Vec2 weights.
LiveTalk's upstream code is licensed CC BY-NC-SA 4.0.

Example inputs · [portrait.jpg](portrait.jpg) · [sample-speech.wav](sample-speech.wav)

```bash
bash tianyi/models/livetalk/run.sh --image /workspace/tianyi/models/livetalk/portrait.jpg \
    --audio /workspace/tianyi/models/livetalk/sample-speech.wav --prompt 'A person speaks to the camera' \
    --output outputs/avatar.mp4
python3 -m evaluation.vbench_i2v.evaluate --model livetalk
```

The archived run used BF16 and four denoising steps per causal block. It scored
**0.7245655106462792** over 15 VBench I2V images, prompts and seeds. Each request
used the same five-second author audio. The MP4 contains the generated video
stream, which is what VBench scored.

The public revisions in [config.json](config.json) supply the archived
checkpoint tensors and the tokenizer and audio-encoder files used in inference.

[Author code and license](https://github.com/GAIR-NLP/LiveTalk/tree/e0d555fc5edf8516fbed2c955f1c0f4b32476abb) · [Weights](https://huggingface.co/GAIR/LiveTalk-1.3B-V0.1/tree/be14ffdf356e73e328db88595ccf62e7e1374b74) · [Evaluation](../../../evaluation/vbench_i2v/README.md)
