# Tune-A-Video Bear Guitar on MetaX C500

Tune-A-Video adapts a text-to-image model to short clips. This checkpoint was tuned on a bear playing guitar. The shared A100 and C500 preset generates eight frames at 512 × 512 and 8 fps, using FP16, 50 PNDM steps and guidance 7.5. [Published weights](https://huggingface.co/Tune-A-Video-library/mo-di-bear-guitar/tree/57f894eeae3a18a86958bfd34f7f5038e5e53231)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. The launcher downloads the checkpoint on first use.

~~~sh
tianyi/platforms/MUXI_C500/tuneavideo_bear_guitar/run.sh \
  --prompt 'A bear playing guitar' --seed 42 --output /outputs/bear.mp4
~~~

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) generates one clip per prompt and reports the mean across 16 dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model tuneavideo_bear_guitar
~~~
