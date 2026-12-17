# Wan2.1-Fun V1.1 1.3B InP on MLU590

[Wan2.1-Fun InP](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-InP/tree/fc913c34361f4ec879e2f9c78b4f11ae50a937d1) can generate video from a prompt alone. The [VideoX-Fun workflow](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515) supplies an empty video and mask. The output has 81 frames at 832 × 480 and 16 fps.

## Inference

The runner downloads the weights from Hugging Face and reads the [shared A100 tables](../chronoedit_14b/README.md#inference) for initial noise. One MLU590 keeps the BF16 components in memory. A100 offloads them between calls. Both use the [same sampler](../../../models/wan21_fun_v11_1_3b_inp/config.json) with 50 flow-matching steps, guidance 6 and TeaCache disabled.

```sh
bash tianyi/platforms/MLU_590/wan21_fun_v11_1_3b_inp/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan-inp.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_fun_v11_1_3b_inp
```

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts and seeds 42–56. The CPU scorer averages 16 dimensions. The recorded scores were **0.583741** on MLU590 and **0.585195** on A100.
