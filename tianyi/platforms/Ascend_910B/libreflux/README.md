# LibreFLUX on Ascend 910B

The [pinned LibreFLUX revision](../../../models/libreflux/config.json) supplies both the [weights and custom pipeline](https://huggingface.co/jimmycarter/LibreFLUX).

```bash
bash tianyi/platforms/Ascend_910B/libreflux/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/libreflux/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model libreflux
```
