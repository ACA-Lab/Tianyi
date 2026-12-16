# Text2Video-Zero GTA5 on MLU590

[PAIR’s GTA5 DreamBooth weights](https://huggingface.co/PAIR/text2video-zero-controlnet-canny-gta5/tree/b999ecc5368f96d57e8b612b8cde0b50673e306d) turn a text prompt into a four-frame clip. The [A100 configuration](../../../models/text2video_zero_gta5/config.json) sets both motion strengths to 12 and renders 256 × 256 frames at 4 fps.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once. The runner downloads the weights from Hugging Face and runs 50 PNDM steps at guidance 7.5. On MLU590 the UNet rounds convolution results to FP16 before adding the bias.

```bash
bash tianyi/platforms/MLU_590/text2video_zero_gta5/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/gta5.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 text prompts. The CPU scorer averages 16 dimensions across the generated clips. The recorded means were **0.420188** on MLU590 and **0.416406** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model text2video_zero_gta5
```
