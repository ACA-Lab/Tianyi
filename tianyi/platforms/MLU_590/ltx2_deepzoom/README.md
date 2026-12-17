# LTX-2 DeepZoom on MLU590

[DeepZoom](https://huggingface.co/oumoumad/deepzoom-lora) is a camera zoom LoRA for [LTX-2 19B](https://huggingface.co/Lightricks/LTX-2). The workflow applies DeepZoom at strength 1.0 and the distilled LoRA at 0.5. The first run downloads both adapters, the FP8 checkpoint and the Gemma text encoder from Hugging Face.

## Inference

```sh
bash tianyi/platforms/MLU_590/ltx2_deepzoom/run.sh \
  --prompt 'A slow zoom into the face of a clock' --seed 42 --output /outputs/clock.mp4
```

The [workflow](../../../models/ltx19_t2v_workflow.json) generates 65 frames at 576 × 320 and 24 fps with eight Euler ancestral CFG++ steps and CFG 4. Gemma and the denoiser run on MLU590. The video and audio VAEs run on CPU.

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx2_deepzoom
```

The evaluator uses the 15 unmodified VBench prompts and seeds 42–56 from A100. It scores the videos on CPU and averages the 16 dimension scores. The MLU590 run scored **0.589480**.
