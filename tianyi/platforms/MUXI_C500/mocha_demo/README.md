# MoCha Demo on MetaX C500

MoCha generates a speaking video from a prompt and an audio clip. One
C500 runs the text and audio encoders. The second runs BF16 denoising
and VAE decoding in turn. The launcher downloads the [MoCha weights](https://huggingface.co/CongWei1230/MoCha-Demo/tree/35850518267d7ab5ed5de5b84b8c61fee2c44191)
and their pinned dependencies.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICES` to the two allocated render nodes, separated
by a comma. Put a mono PCM WAV file in `outputs/speech.wav` and run from
the repository root.

```sh
tianyi/platforms/MUXI_C500/mocha_demo/run.sh --audio /outputs/speech.wav \
  --prompt 'A person speaks to the camera.' --seed 42 --output /outputs/mocha.mp4
```

## Evaluation

The [VCTK evaluation](../../../../evaluation/mocha_vctk_syncnet/README.md)
uses the same 15 utterances, seeds and initial BF16 tensors as the A100 run.

Follow the [noise export instructions](../../../../evaluation/mocha_vctk_syncnet/README.md)
on A100. Copy the resulting `noise/` directory into `outputs/mocha/` on the
C500 host and run with both cards selected.

```sh
python3 -m evaluation.mocha_vctk_syncnet.evaluate_MUXIC500
```
