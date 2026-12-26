# X-mix V2.0 on Ascend 910B

The [X-mix checkpoint](https://huggingface.co/les-chien/X-mix) and [OrangeMix VAE](https://huggingface.co/WarriorMama777/OrangeMixs) download from Hugging Face. Two DPM++ SDE Karras passes produce a 1024 × 1024 image.

```bash
bash tianyi/platforms/Ascend_910B/x_mix_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/x_mix_v2/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model x_mix_v2
```
