# Wan2.2-VACE-Fun A14B on MLU590

This text-to-video configuration uses a blank video and a mask covering every frame. The high- and low-noise experts run in BF16 on one MLU590 and move to host memory between stages. The sampler uses 50 flow-matching steps, guidance 5 and shift 12.

## Inference

Run from the repository root. The first run downloads the [weights](https://huggingface.co/alibaba-pai/Wan2.2-VACE-Fun-A14B) from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/wan22_vace_fun_a14b/run.sh \
  --prompt 'A person swimming in the ocean' \
  --seed 42 --output /outputs/wan22_vace_fun_a14b.mp4
```

The output contains 81 frames at 832 × 480 and 16 fps.

## VBench

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan22_vace_fun_a14b
```

The evaluator generates 15 videos from the VBench text prompts and averages the 16 dimension scores. Seeds run from 42 to 56. Results are saved under `outputs/wan22_vace_fun_a14b/`.
