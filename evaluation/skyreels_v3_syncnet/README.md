# SkyReels V3 audio-to-video evaluation

## MetaX C500

The [runner](../../tianyi/platforms/MUXI_C500/skyreels_v3_a2v/README.md)
pairs the base portrait of `id0888` from [willalexm’s Synthetic Identity Faces](https://huggingface.co/datasets/willalexm/synthetic-identity-faces)
with the first 1.8 seconds of each of 15 [LibriSpeech test-clean](https://www.openslr.org/12/)
recordings (© 2014 Vassil Panayotov). Both datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```sh
python3 -m evaluation.skyreels_v3_syncnet.evaluate_MUXIC500
```

The [fixtures](fixtures.json) use seeds 42–56. SyncNet scores the AAC
audio in each MP4 and accepts face tracks of at least 20 frames.
The mean distance across the 15 clips was 7.730194 on A100 and 7.486587
on C500. Lower distances indicate closer synchronization.
