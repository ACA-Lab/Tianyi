# Yume-5B-720P on MetaX C500

[Yume-5B](https://github.com/stdstu12/YUME) turns a still image and a prompt into a video. C500 runs the [A100 sampler](../../../models/yume_5b_720p/infer.py) in eager mode with four Euler steps in BF16. The short evaluation requests 33 frames at 832 × 480. The sampler exports 29 frames at 16 fps.

## Inference

[Build the shared image](../README.md#setup) from the repository root, select the assigned card. The first run downloads the [Hugging Face checkpoint](https://huggingface.co/stdstu123/Yume-5B-720P) pinned in the [shared configuration](../../../models/yume_5b_720p/config.json).

Example input · [input.jpg](../../../models/yume_5b_720p/input.jpg)

~~~sh
bash tianyi/platforms/MUXI_C500/yume_5b_720p/run.sh \
  --image /workspace/tianyi/models/yume_5b_720p/input.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42
~~~

The video is saved to `outputs/yume-5b.mp4`.

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) downloads the 15 image and prompt pairs, generates one clip per pair with seeds 42 through 56 and averages ten dimension scores.

~~~sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model yume_5b_720p
~~~
