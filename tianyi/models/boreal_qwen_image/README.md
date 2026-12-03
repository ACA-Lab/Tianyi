# Boreal Qwen-Image

Apply the general adapter at scale 1 and the portrait adapter at 0.7 over Qwen-Image. The archived run generated 512 × 512 images at 20 steps and true CFG 4 with a CPU generator. It used sequential CPU offload on one A100. [Model](https://huggingface.co/kudzueye/boreal-qwen-image/tree/4a028722116f0e858791db0642e6e763d8720662) · [Configuration](config.json)

```sh
bash tianyi/models/boreal_qwen_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/boreal_qwen_image/bench.png
```

GenEval accepted 68/80 single-object images and 7/20 two-object images across 100 prompts. Mean category accuracy was **0.6**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model boreal_qwen_image
```
