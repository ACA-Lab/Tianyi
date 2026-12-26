# Wan2.1-Fun-1.3B-InP on MLU590

[Wan2.1-Fun InP](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-InP) supports both video inpainting and text-to-video generation. This example follows the author’s text-only path with an empty video and mask. The BF16 model stays on one MLU590. The CPU computes the rotary embeddings in double precision.

## Inference

Use the [shared image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the [pinned checkpoint](../../../models/wan21_fun_1_3b_inp/config.json) from Hugging Face. The A100 and MLU runners both use 50 Euler steps, guidance 6 and TeaCache with a 0.1 threshold. The MP4 contains 81 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/MLU_590/wan21_fun_1_3b_inp/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan21_fun_1_3b_inp/sample.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_fun_1_3b_inp
```

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with seeds 42–56 and averages the 16 dimension scores. Three CLIP dimensions run on MLU and the other 13 run on CPU. Results go to `outputs/wan21_fun_1_3b_inp/vbench-t2v15-mlu590/`.
