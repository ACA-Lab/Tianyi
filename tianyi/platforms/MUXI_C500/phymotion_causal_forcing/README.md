# PhyMotion Causal Forcing 1.3B on MetaX C500

[PhyMotion](https://github.com/h6kplus/PhyMotion/tree/78f9544b2bae3c2cecafe06e169669310cc69272)
uses a motion LoRA to generate videos from text. Each prompt produces
45 frames at 832 × 480 and 16 fps. The [A100 preset](../../../models/phymotion_causal_forcing/config.json)
uses BF16, timesteps 1000, 750, 500 and 250, guidance 3 and three latent
frames per block.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads the
[PhyMotion LoRA](https://huggingface.co/6kplus/PhyMotion-CausalForcing-1.3B/tree/1f63f1ac9f178a8880e5df2a325cdd6affc67b82),
[Wan 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) and the
[chunkwise Causal Forcing checkpoint](https://huggingface.co/zhuhz22/Causal-Forcing/blob/2f8eb8bb6eeb1238da9d13e5420d342a74d634a6/chunkwise/causal_forcing.pt) from Hugging Face.

~~~sh
tianyi/platforms/MUXI_C500/phymotion_causal_forcing/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
~~~

## Evaluation

The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) uses the same 15 prompts and seeds as A100 and reports the mean across 16 dimensions.

~~~sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model phymotion_causal_forcing
~~~
