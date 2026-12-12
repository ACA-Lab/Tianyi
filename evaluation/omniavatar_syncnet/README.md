# OmniAvatar 14B evaluation on C500

The evaluation uses the first 1.8 seconds of 15 LibriSpeech test-clean
utterances and one fixed portrait. SyncNet measures the distance between
mouth motion and the AAC track in each generated clip.
[LibriSpeech](https://www.openslr.org/12/)
· [Portrait source, CC BY 4.0](https://commons.wikimedia.org/wiki/File:2025-10-19_Buchmesse_Alaric_Yuson_Rapper_Anygma_(15).jpg)

Capture the BF16 initial latents on an A100 and use the same output directory
on the C500 host.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/omniavatar_14b" \
  bash scripts/run_a100.sh a100-cu124 python -m evaluation.omniavatar_syncnet._a100_noise
python3 -m evaluation.omniavatar_syncnet.evaluate_MUXIC500
```

The mean SyncNet distance across the 15 clips was 7.1989 on C500 and 7.1457
on A100.
