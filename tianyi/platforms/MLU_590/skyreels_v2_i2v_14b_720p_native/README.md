# SkyReels V2 I2V 14B on MLU590

[SkyReels V2](https://huggingface.co/Skywork/SkyReels-V2-I2V-14B-720P) animates a reference image from a text prompt. The [720P configuration](../../../models/skyreels_v2_i2v_14b_720p_native/config.json) uses 50 UniPC steps, guidance 5 and shift 3. Each clip contains 121 frames at 24 fps.

## Inference

The first run downloads the pinned checkpoint and tokenizer from Hugging Face. The CPU holds inactive transformer blocks. One MLU590 runs the active block in BF16 with FlashAttention 2 and decodes frames in FP32.

Example input · [bear.jpg](../../../models/skyreels_v2_i2v_14b_720p_native/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/skyreels_v2_i2v_14b_720p_native/run.sh \
  --image /workspace/tianyi/models/skyreels_v2_i2v_14b_720p_native/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md) downloads 15 reference images, generates clips with seeds 42–56 and scores them on MLU590.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model skyreels_v2_i2v_14b_720p_native
```

The mean over ten dimensions was 0.843095 on MLU590 and 0.860508 on A100.
