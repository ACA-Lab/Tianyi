# SkyReels V1 Hunyuan T2V

The one-A100 run quantizes the transformer and Llama text encoder with TorchAO float8 weight-only quantization. It uses parameter-level CPU offload with pinned memory and samples 97 frames at 960 × 544 in 30 steps. The output frame rate is 24 fps. [Checkpoint](https://huggingface.co/Skywork/SkyReels-V1-Hunyuan-T2V/tree/b9085e5b3f96f09a1f5161848c5c3a8f69b254d4) · [Author code](https://github.com/SkyworkAI/SkyReels-V1/tree/cb0ceaa2bef25772ba3096d740922f596b660c17) · [Component revisions and parameters](config.json)

```sh
bash tianyi/models/skyreels_v1_hunyuan_t2v/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/skyreels_v1_hunyuan_t2v.mp4
```

Run `M001882-t2v-09` scored all 15 videos. The mean over the 16 VBench dimensions was **0.645365**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model skyreels_v1_hunyuan_t2v
```
