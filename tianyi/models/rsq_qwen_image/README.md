# RSQ Qwen-Image

Apply the named adapter at scale 1 over Qwen-Image. The archived run generated 1024 × 1024 images at 50 steps and true CFG 5 with a CPU generator. It used sequential CPU offload on one A100. [Model](https://huggingface.co/starsfriday/Qwen-Image-NSFW/tree/f60a04083307110de694ef7cc03fd8bc424382b3) · [Configuration](config.json)

```sh
bash tianyi/models/rsq_qwen_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/rsq_qwen_image/bench.png
```

GenEval accepted 78/80 single-object images and 19/20 two-object images across 100 prompts. Mean category accuracy was **0.9625**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model rsq_qwen_image
```
