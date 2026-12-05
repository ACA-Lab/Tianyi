# LongCat Avatar on LibriSpeech

Run the 15 fixed test-clean cases from the repository root:

```bash
GPU_ID=0,1,2,3 python -m evaluation.longcat_avatar_librispeech.evaluate
```

The evaluator uses the first 3.72 seconds of each utterance, its transcript-derived prompt and a single reference portrait. Sample seeds are 42–56. The distilled model generates 93 frames at 25 FPS with eight inference steps. SyncNet uses the audio muxed into each generated clip.

The archived mean SyncNet distance was **8.30487404**, with mean confidence **7.14383388**. The portrait subject differs from the speakers. This score measures audiovisual synchrony on the fixed inputs. Training overlap is unknown.

[LibriSpeech test-clean](https://www.openslr.org/12) · [Portrait by Jaramo81](https://commons.wikimedia.org/wiki/File:2025-10-19_Buchmesse_Alaric_Yuson_Rapper_Anygma_(15).jpg) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
