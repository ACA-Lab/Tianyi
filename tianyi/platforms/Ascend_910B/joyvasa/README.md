# JoyVASA on Ascend 910B

The runner downloads [JoyVASA](https://huggingface.co/jdh-algo/JoyVASA), [LivePortrait](https://huggingface.co/KlingTeam/LivePortrait) and [Chinese HuBERT](https://huggingface.co/TencentGameMate/chinese-hubert-base). Use `--animation-mode animal` for an animal portrait.

```sh
bash tianyi/platforms/Ascend_910B/joyvasa/run.sh --image /workspace/tianyi/models/joyvasa/portrait.jpg \
    --audio /workspace/tianyi/models/joyvasa/sample-speech.wav --output /outputs/avatar.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) pairs five animal portraits and ten human portraits with the [authors' speech sample](https://github.com/jdh-algo/JoyVASA/tree/916a90f8de490e8648fee460c1200bd5d9a795af/assets/examples/audios).

```sh
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model joyvasa
```
