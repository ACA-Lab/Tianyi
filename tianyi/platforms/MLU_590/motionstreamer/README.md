# MotionStreamer on MLU590

MotionStreamer generates normalized 272-dimensional HumanML3D motion features from text.

~~~sh
tianyi/platforms/MLU_590/motionstreamer/run.sh \
  --prompt "A person walks slowly forward" --seed 42 --output /outputs/motion.npy
python3 evaluation/humanml3d_tmr/evaluate_MLU590.py --model motionstreamer
~~~

The evaluation uses the fixed HumanML3D TMR-15 pool.
