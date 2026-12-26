# BigLoveKlein1 FP8 on Ascend 910B

The [FP8 checkpoint](https://huggingface.co/Granddyser/flux-klein-9b-Biglove-Collection) uses the [Qwen3-8B encoder](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-9B). Allow 16.4 GB in the output directory to merge its four shards.

```bash
bash tianyi/platforms/Ascend_910B/biglove_klein_1_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/biglove_klein_1_fp8/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model biglove_klein_1_fp8
```
