# Wan2.1-Fun-14B-InP on MLU590

[Wan2.1-Fun-14B-InP](https://huggingface.co/alibaba-pai/Wan2.1-Fun-14B-InP) animates a first frame from a text prompt. The [A100 configuration](../../../models/wan21_fun_14b_inp/config.json) generates 49 frames at 640 × 384 and 16 fps with 50 FlowMatch Euler steps and guidance 6.

## Inference

The launcher downloads the checkpoint from Hugging Face. One MLU590 runs the model in BF16, with inactive components kept in host memory.

Example input · [bear.jpg](../../../models/wan21_fun_14b_inp/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/wan21_fun_14b_inp/run.sh \
  --image /workspace/tianyi/models/wan21_fun_14b_inp/bear.jpg \
  --prompt 'a bear catching a fish' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_fun_14b_inp
```

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md) downloads 15 image and prompt pairs and uses seeds 42–56. The score averages ten dimensions over the same short clips used for the A100 comparison.
