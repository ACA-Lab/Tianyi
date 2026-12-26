# Wan2.2 I2V A14B Q6_K on MLU590

This Wan2.2 variant animates an input image using high- and low-noise Q6_K GGUF weights. The shared image downloads the weights from Hugging Face and runs both stages of the A100 graph on one MLU590. The workflow uses 40 UniPC steps with guidance 3.5. MLU590 processes long self-attention queries in blocks while keeping all keys and values available to each block. [Checkpoint](https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF/tree/6c6717459277b9cd1f72579d78a0fd62a79e57dc) · [Workflow](../../../models/wan22_i2v_a14b_q6_k/workflow.json)

## Inference

ComfyUI writes an 832 × 480 MP4 with 81 frames at 16 fps.

Example input · [bear.jpg](../../../models/wan22_i2v_a14b_q6_k/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/wan22_i2v_a14b_q6_k/run.sh \
  --image /workspace/tianyi/models/wan22_i2v_a14b_q6_k/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan22_i2v_a14b_q6_k/sample.mp4
```

## Evaluation

The evaluator downloads the 15 fixed VBench I2V reference images, generates one clip per prompt, and scores all ten dimensions on MLU. The archived mean was **0.893237**. [VBench protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_i2v_a14b_q6_k
```

Videos and `vbench_metrics.json` are saved under `outputs/wan22_i2v_a14b_q6_k/vbench-i2v15-mlu590/`.
