# SoulX-FlashTalk on LibriSpeech

The benchmark pairs one public reference portrait with 15 different speakers
from LibriSpeech test-clean. Each prompt uses the highest-RMS 1.12-second
speech window. The evaluator downloads the data and measures audiovisual
synchronization with SyncNet mean distance.
[LibriSpeech test-clean](https://www.openslr.org/12/) ·
[Reference portrait](https://commons.wikimedia.org/wiki/File:2025-10-19_Buchmesse_Alaric_Yuson_Rapper_Anygma_(15).jpg)
by Jaramo81, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## MetaX C500

Capture the benchmark noise on one A100 and copy `a100-noise/` to the
C500 evaluation output directory.

~~~sh
TIANYI_OUTPUT_DIR="$PWD/outputs/soulx_flashtalk-muxic500" GPU_ID=0 \
  bash scripts/run_a100.sh a100-cu124-py310 python -m evaluation.flashtalk_syncnet._a100_noise
~~~

~~~sh
python3 -m evaluation.flashtalk_syncnet.evaluate_MUXIC500
~~~

The evaluator writes the 28-frame videos and the CPU SyncNet scores in the
output directory. SyncNet mean distance was **8.37441** on A100 and
**8.38775** on C500 across all 15 clips. Pass `--score-only` to score a
completed run again.
