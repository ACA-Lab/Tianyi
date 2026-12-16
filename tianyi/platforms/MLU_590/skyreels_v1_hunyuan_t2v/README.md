# SkyReels V1 Hunyuan T2V on MLU590

[SkyReels V1](https://github.com/SkyworkAI/SkyReels-V1/tree/cb0ceaa2bef25772ba3096d740922f596b660c17) generates a 97-frame video from a text prompt. The runner downloads the [transformer](https://huggingface.co/Skywork/SkyReels-V1-Hunyuan-T2V/tree/b9085e5b3f96f09a1f5161848c5c3a8f69b254d4) and [HunyuanVideo components](https://huggingface.co/hunyuanvideo-community/HunyuanVideo/tree/e8c2aaa66fe3742a32c11a6766aecbf07c56e773) from Hugging Face. TorchAO quantizes the transformer and Llama weights to FP8 on one MLU590. The CPU holds inactive weights between calls.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The [A100 configuration](../../../models/skyreels_v1_hunyuan_t2v/config.json) uses 30 steps, guidance 6 and embedded guidance 1. The output is 960 × 544 at 24 fps.

```sh
bash tianyi/platforms/MLU_590/skyreels_v1_hunyuan_t2v/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/skyreels.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips with seeds 42–56. The 16-dimension mean was **0.638028** on MLU590 and **0.645365** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model skyreels_v1_hunyuan_t2v
```
