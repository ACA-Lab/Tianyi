# Tune-A-Video DF Bear Guitar on MetaX C500

This Tune-A-Video checkpoint was trained on a clip of a bear playing guitar.
It generates three frames at 512 × 512 and 8 fps. The [A100 pipeline](../../../models/tuneavideo_df_bear_guitar/)
runs in FP16 with the checkpoint’s PNDM scheduler, 50 steps and guidance 7.5.

## Inference

Build the [shared C500 image](../../../../dockerfiles/README.md) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads
the [DF checkpoint](https://huggingface.co/Tune-A-Video-library/df-cpt-mo-di-bear-guitar/tree/0cccc313f58e3e3086b386871f0be3e0476d0e7a).

~~~sh
bash tianyi/platforms/MUXI_C500/tuneavideo_df_bear_guitar/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
~~~

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates one clip per
prompt with seeds 42–56 and scores all 15 clips on CPU across 16 dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model tuneavideo_df_bear_guitar
~~~
