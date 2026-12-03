# Flash SD3

The archived Flash SD3 pipeline wraps the FP16 SD3 Medium transformer in the publisher’s PEFT adapter, loads both CLIP encoders and uses the author’s Flash flow-matching Euler scheduler on one A100. The archived run used 1024 × 1024 images, 4 steps, guidance 0 and a CUDA generator. [Adapter](https://huggingface.co/jasperai/flash-sd3/tree/fb184d916f9193a81a4264758eb0ebbff1c56b69) · [Base](https://modelscope.cn/models/stabilityai/stable-diffusion-3-medium-diffusers/files?Revision=df43a3967b6129b45c7298ed587c59bf4a709531) · [Scheduler](https://github.com/initml/diffusers/blob/53dcfcf3f3009a79fd484eed9b09ea76189da434/src/diffusers/schedulers/scheduling_flash_flow_match_euler_discrete.py) · [Configuration](config.json)

```sh
bash tianyi/models/flash_sd3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flash_sd3/bench.png
```

GenEval accepted 80/80 single-object images and 14/20 two-object images. Mean category accuracy was **0.85**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flash_sd3
```
