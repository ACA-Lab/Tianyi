# LTX-2.3 Distilled NVFP4 on MLU590

[This 22B checkpoint](https://huggingface.co/protoLabsAI/LTX-2.3-22B-distilled-NVFP4/tree/9901f20df6a9776fc774b662bdfac40fb411915d) generates audio and video from a text prompt. The [A100 workflow](../../../models/ltx23_distilled_nvfp4/workflow.json) uses eight Euler ancestral CFG++ steps and guidance 1. The denoiser runs on MLU590 in BF16. Both platforms run Gemma and the audio and video decoders on CPU.

## Inference

From the repository root, run the following command to download the [pinned weights](../../../models/ltx23_distilled_nvfp4/config.json) and generate a 576 × 320 video with 33 frames at 24 fps.

```sh
bash tianyi/platforms/MLU_590/ltx23_distilled_nvfp4/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/ltx.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_distilled_nvfp4
```

The [VBench subset](../../../../evaluation/vbench_t2v/) uses 15 prompts and seeds 42–56. The three CLIP metrics run on MLU590 and the other 13 run on CPU. The score covers video only.
