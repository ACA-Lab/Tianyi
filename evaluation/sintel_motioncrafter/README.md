# MotionCrafter Sintel diagnostic

The diagnostic uses the first eight frames of Sintel `alley_1` in order. Resize 436 × 1024 to 320 × 751, then take the center crop at x=87. The evaluator rescales disparity by the resize factor, takes its reciprocal, and fits an affine transform from predicted depth for each frame. It reports the mean RMSE in inverse-disparity units. The archived mean was **0.2616516165**. This subset has no camera calibration for measuring metric depth. [Dataset](https://huggingface.co/datasets/Alexhe101/sintel_eval/tree/0ee52dd22e536edf84a67be2b85f5a7762f00458)
