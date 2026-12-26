# Remade Fantasy Landscapes on MLU590

Fantasy Landscapes is a Wan2.1 LoRA for animating landscapes. The A100 workflow uses it with the Wan2.1 I2V 14B checkpoint to animate a reference image with a text prompt. The shared MLU590 image downloads the adapter and weights from Hugging Face, expands the scaled FP8 weights to BF16 and runs 12 UniPC steps with CFG 6 and flow shift 3. It keeps 20 transformer blocks in host memory between uses and moves them to the MLU for their forward passes. [Adapter](https://huggingface.co/Remade-AI/Fantasy-Landscapes/tree/d7a186622e6f8071c13a0304b5e954d460f86447) · [Workflow](../../../models/remade_fantasy_landscapes/workflow.json)

## Inference

The command writes a 384 × 384 MP4 with 9 frames at 8 fps.

Example input · [landscape.jpg](../../../models/remade_fantasy_landscapes/landscape.jpg)

```sh
bash tianyi/platforms/MLU_590/remade_fantasy_landscapes/run.sh \
  --image /workspace/tianyi/models/remade_fantasy_landscapes/landscape.jpg \
  --prompt 'A castle rises from the clouds as the camera moves forward.' \
  --seed 42 --output /outputs/remade_fantasy_landscapes/sample.mp4
```

## Evaluation

The evaluator downloads the 15 VBench I2V condition images and uses their published prompts. It checks each video for 9 decodable frames and scores ten dimensions on CPU in the shared image. The archived MLU590 run scored **0.766667** on this subset. [VBench I2V protocol](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model remade_fantasy_landscapes
```

Videos and `vbench_metrics.json` are saved under `outputs/remade_fantasy_landscapes/vbench-i2v15-mlu590/`.
