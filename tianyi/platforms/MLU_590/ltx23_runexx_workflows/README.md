# RuneXX LTX-2.3 on MLU590

The [RuneXX Basic I2V workflow](https://huggingface.co/RuneXX/LTX-2.3-Workflows/blob/2b38e089a3bda031c3903970f888074fc9b4b7e9/LTX-2.3_-_I2V_T2V_Basic_for_checkpoint_models.json) turns a still image and a prompt into a short clip with audio. The launcher downloads LTX-2.3 22B Dev, the distilled LoRA, Gemma and the 2× upscaler from the [same Hugging Face revisions as A100](../../../models/ltx23_runexx_workflows/config.json).

## Inference

Example input · [bear.jpg](../../../models/ltx23_runexx_workflows/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltx23_runexx_workflows/run.sh \
  --image /workspace/tianyi/models/ltx23_runexx_workflows/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

The first stage runs eight steps with LoRA strength 0.5. After spatial upscaling, the second stage runs three more steps. The graph requests 832 × 480 and produces 25 frames at 832 × 448 and 24 fps. Both platforms decode the video with the VAE on CPU.

## VBench I2V

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_runexx_workflows
```

The evaluator uses the same 15 images and prompts as A100, checks the frame count and averages the ten VBench I2V scores.
