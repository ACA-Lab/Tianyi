# Wan2.2 speech-to-video synchronization

The 15 clips are 4–5.5 seconds long and come from distinct speakers in the LibriSpeech test-clean split. The [fixture list](fixtures.json) fixes their source filenames and order. The reference is a 512 × 512 crop of *2025-10-19 Buchmesse Alaric Yuson Rapper Anygma (15).jpg* by Jaramo81, used under CC BY 4.0. The same portrait is used for every speaker. [LibriSpeech](https://www.openslr.org/12) · [Portrait source](https://commons.wikimedia.org/wiki/File:2025-10-19_Buchmesse_Alaric_Yuson_Rapper_Anygma_(15).jpg) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

```sh
python3 evaluation/wan_s2v_syncnet/evaluate.py --output-dir outputs/wan22_s2v_14b_q6_k
```

The evaluator creates separate scoring clips with the conditioning audio at zero offset and trims them to the audio–video overlap. SyncNet estimates the best offset for the detected face tracks. The primary metric is mean embedding distance across scored clips. Lower is better. The original 15-clip run averaged **8.561970** and detected a face track in every clip. [SyncNet](https://github.com/joonson/syncnet_python)

## MetaX C500

Use the [Wan2.2 S2V Q6_K launcher](../../tianyi/platforms/MUXI_C500/wan22_s2v_14b_q6_k/README.md)
with the shared C500 image. The evaluator prepares the same LibriSpeech
inputs and scores the 15 silent videos against their conditioning audio
using SyncNet on CPU.

```sh
python3 -m evaluation.wan_s2v_syncnet.evaluate_MUXIC500
```
