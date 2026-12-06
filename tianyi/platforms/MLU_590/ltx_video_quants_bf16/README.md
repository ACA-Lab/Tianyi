# LTX-Video 0.9 2B BF16 on MLU590

This LTX-Video checkpoint animates a reference image from a text prompt.

~~~sh
tianyi/platforms/MLU_590/ltx_video_quants_bf16/run.sh \
  --image /outputs/reference.jpg --prompt "A dog runs through a field" \
  --seed 42 --output /outputs/sample.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx_video_quants_bf16
~~~

The evaluator runs the VBench image-to-video subset.

Place the input at `outputs/reference.jpg`.
