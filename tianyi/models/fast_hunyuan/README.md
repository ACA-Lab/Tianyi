# FastHunyuan

Generate a 33-frame video on one A100 using the distilled FastHunyuan transformer, both text encoders and the Hunyuan VAE from the published checkpoint. The archived settings use six reverse Euler flow steps, shift 17, embedded guidance 7 and CPU offload. The native writer saves 512 × 320 video at 24 fps. [Model and weights](https://huggingface.co/FastVideo/FastHunyuan/tree/7113d8031b751b8734bdc08d60d2cbe27b16dca2) · [Tencent inference code](https://github.com/Tencent-Hunyuan/HunyuanVideo/tree/e748c73ac064728bf6bd15b1cdb8161e55a4f331) · [Sampling settings](config.json)

```sh
bash tianyi/models/fast_hunyuan/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/fast_hunyuan/swimming.mp4
```

Run `M000645-fasthunyuan-vbench15-20261124` generated and decoded one video for each of the 15 frozen prompts (seeds 42–56). It scored **0.672944** on `vbench_macro_mean_16_proxy_33f_1of5`. This 33-frame proxy evaluates one or two videos per dimension and averages the 16 dimension scores equally. The standard VBench setting uses five videos per prompt. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model fast_hunyuan
```
