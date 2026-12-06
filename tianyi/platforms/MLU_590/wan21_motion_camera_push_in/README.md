# Wan2.1 Motion Camera Push-In on MLU590

This Wan2.1 motion LoRA animates an image with a camera push-in.

~~~sh
tianyi/platforms/MLU_590/wan21_motion_camera_push_in/run.sh \
  --image /outputs/reference.jpg --prompt "A bear in the water" \
  --seed 42 --output /outputs/sample.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_motion_camera_push_in
~~~

The evaluator runs the VBench image-to-video subset.

Place the input at `outputs/reference.jpg`.
