# Anything v3.0 (xiaolxl) on Ascend 910B

The first run downloads [Anything v3.0 (xiaolxl)](https://huggingface.co/xiaolxl/Stable-diffusion-models).
The preset uses 512 × 512, 50 PNDM steps and guidance 7.5.
PNDM updates run on the CPU.

```sh
tianyi/platforms/Ascend_910B/anything_v3_xiaolxl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```sh
python3 -m evaluation.geneval.evaluate_ascend910b --model anything_v3_xiaolxl
```
