# LTX-2 19B on MLU590

[LTX-2](https://huggingface.co/Lightricks/LTX-2) generates video and audio from a text prompt. This example uses the [A100 workflow](../../../models/ltx_2_19b/workflow.json) with the FP8 development checkpoint and the FP4 Gemma encoder. One MLU590 runs the model in BF16. The CPU unpacks quantized weights, and the sampler keeps up to 30 GiB of decoded weights on the card.

## Inference

Build the [shared image](../../../../dockerfiles/README.md#mlu590-images) first. The runner fetches both [pinned files](../../../models/ltx_2_19b/config.json) from Hugging Face. Euler takes 40 steps with the normal schedule and CFG 4. The MP4 contains 121 frames at 768 × 512 and 24 fps.

```bash
bash tianyi/platforms/MLU_590/ltx_2_19b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_2_19b/sample.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx_2_19b
```

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts and seeds 42–56. The three CLIP dimensions run on MLU and the other 13 run on CPU. Videos and scores go to `outputs/ltx_2_19b/vbench-t2v15-mlu590/`.
