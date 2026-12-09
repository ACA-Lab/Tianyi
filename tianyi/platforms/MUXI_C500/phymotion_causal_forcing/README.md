# PhyMotion Causal Forcing 1.3B on MetaX C500

PhyMotion applies a motion LoRA to the chunkwise Causal Forcing checkpoint for Wan 2.1 text-to-video generation. The shared [A100 preset](../../../models/phymotion_causal_forcing/config.json) uses BF16, timesteps 1000, 750, 500 and 250, guidance 3, and three latent frames per block. Each prompt produces 45 frames at 832 × 480 and 16 fps. [Author implementation](https://github.com/h6kplus/PhyMotion/tree/78f9544b2bae3c2cecafe06e169669310cc69272)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. The launcher downloads the pinned LoRA, Wan 2.1 and Causal Forcing weights from Hugging Face on first use.

~~~sh
tianyi/platforms/MUXI_C500/phymotion_causal_forcing/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
~~~

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) uses the same 15 prompts and seeds as A100 and reports the mean across 16 dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model phymotion_causal_forcing
~~~
