# LTX-2.3 Dev FP8 on MLU590

[LTX-2.3 Dev FP8](https://huggingface.co/Lightricks/LTX-2.3-fp8/tree/1d756cd27fa11c0896c4dfee093cd1bf36c7f7a1) generates video with synchronized audio from a text prompt. The [A100 workflow](../../../models/ltx23_dev_fp8/workflow.json) uses 15 Euler steps, the normal schedule and CFG 4. Each clip has 121 frames at 960 × 544 and 24 fps.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the [checkpoint and Gemma encoder](../../../models/ltx23_dev_fp8/config.json) from Hugging Face. The CPU converts the FP8 weights to BF16. Gemma, denoising and both decoders run on MLU590.

```sh
bash tianyi/platforms/MLU_590/ltx23_dev_fp8/run.sh \
    --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_dev_fp8
```

[VBench T2V](../../../../evaluation/vbench_t2v/) generates one clip for each of 15 fixed prompts with seeds 42–56. The CPU judges in the same image report the mean of 16 video metrics. Audio is excluded.
