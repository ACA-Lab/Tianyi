# SRKay Man on Ascend 910B

The first run downloads [SRKay Man](https://huggingface.co/Xhaheen/srkay-man_6-1-2022).
The preset uses 512 × 512, 50 PNDM steps and guidance 7.5.
PNDM updates run on the CPU.

```sh
tianyi/platforms/Ascend_910B/srkay_man/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```sh
python3 -m evaluation.geneval.evaluate_ascend910b --model srkay_man
```
