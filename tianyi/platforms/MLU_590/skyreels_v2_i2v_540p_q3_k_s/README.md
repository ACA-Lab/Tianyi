# SkyReels-V2 I2V 14B 540P on MLU590

[SkyReels-V2](https://huggingface.co/wsbagnsv1/SkyReels-V2-I2V-14B-540P-GGUF) animates a reference image from a text prompt. The [shared workflow](../../../models/skyreels_v2_i2v_540p_q3_k_s/workflow.json) uses the Q3_K_S checkpoint and CLIP Vision H. On MLU590, long self-attention runs one head at a time.

## Inference

The first run downloads the [pinned weights](../../../models/skyreels_v2_i2v_540p_q3_k_s/config.json) from Hugging Face.

Example input · [reference.jpg](../../../models/skyreels_v2_i2v_540p_q3_k_s/reference.jpg)

```sh
bash tianyi/platforms/MLU_590/skyreels_v2_i2v_540p_q3_k_s/run.sh \
  --image /workspace/tianyi/models/skyreels_v2_i2v_540p_q3_k_s/reference.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/skyreels_v2_i2v_540p_q3_k_s/video.mp4
```

The 42 Euler steps use CFG 5 and shift 3. The output is an 832 × 480 MP4 with 49 frames at 24 fps.

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model skyreels_v2_i2v_540p_q3_k_s
```

The [VBench-I2V subset](../../../../evaluation/vbench_i2v/) uses 15 image–prompt pairs and seeds 42–56. The runner checks all 49 frames per clip and averages ten dimensions. This proxy uses one clip per prompt instead of five.
