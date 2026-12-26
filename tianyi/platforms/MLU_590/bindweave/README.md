# BindWeave 14B on MLU590

[BindWeave](https://huggingface.co/ByteDance/BindWeave) turns a reference image and a text prompt into a video. Qwen2.5-VL encodes the image and prompt. The FP16 video model uses 50 UniPC steps, CFG 5 and shift 5. The sampler moves 19 of the 40 transformer blocks between host memory and the MLU590.

## Inference

The first run downloads the [video checkpoint](https://huggingface.co/Kijai/WanVideo_comfy/tree/8260d429d19fd7a72304cad059160b95d843913f/Bindweave) and [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) from Hugging Face and the Wan components from ModelScope.

Example input · [kitchen-00.jpg](../../../models/bindweave/kitchen-00.jpg)

```bash
bash tianyi/platforms/MLU_590/bindweave/run.sh \
  --image /workspace/tianyi/models/bindweave/kitchen-00.jpg \
  --prompt 'A yellow toy bulldozer rolls forward' \
  --seed 42 --output /outputs/bindweave.mp4
```

The output contains 81 frames at 832 × 480 and 16 fps.

## VBench I2V

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model bindweave
```

The evaluator generates 15 videos from the reference images and prompts with seeds 42–56. It saves the videos and scores under `outputs/bindweave/vbench-i2v15-mlu590/`.
