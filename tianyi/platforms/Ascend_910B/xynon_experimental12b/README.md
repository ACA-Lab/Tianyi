# Xynon Experimental12b on Ascend 910B

The first run downloads [Xynon Experimental12b](https://huggingface.co/Xynon/models-moved).
The preset uses 512 × 512, 50 PNDM steps and guidance 7.5.

```sh
tianyi/platforms/Ascend_910B/xynon_experimental12b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```sh
python3 -m evaluation.geneval.evaluate_ascend910b --model xynon_experimental12b
```
