# Wallace and Gromit LTXV LoRA on MetaX C500

The Wallace and Gromit adapter applies a clay-animation style to LTX-Video 0.9.7. The shared A100 workflow uses a 13B base, LoRA strength 1, 30 Euler steps, and guidance 3. The archived video preset is 41 frames at 768 × 480 and 25 fps. [LoRA weights](https://huggingface.co/Cseti/LTXV-13B-LoRA-Wallace_and_Gromit-v1/tree/59522a09ad0529914e12b65863b35bffe29017df) · [LTX-Video base](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. The launcher downloads the pinned weights on first use.

~~~sh
tianyi/platforms/MUXI_C500/ltxv_wallace_gromit/run.sh \
  --prompt 'Walgro style. A woman waits at a bus stop, clay stop-motion animation.' \
  --seed 42 --output /outputs/bus-stop.mp4
~~~

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) uses the same 15 prompts and seeds as A100 and reports a 16-dimension mean for the 41-frame preset.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltxv_wallace_gromit
~~~
