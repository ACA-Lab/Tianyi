# PhyMotion Causal Forcing 1.3B

The author's single-rank pipeline applies the PhyMotion LoRA to the chunkwise distilled Causal Forcing checkpoint and loads the original Wan 2.1 1.3B components. The recorded A100 run used bfloat16, four denoising timesteps (1000, 750, 500, 250), CFG 3 and three latent frames per block. It produced 45 frames at 832 × 480 and 16 fps for each prompt. [Author inference script](https://github.com/h6kplus/PhyMotion/blob/78f9544b2bae3c2cecafe06e169669310cc69272/scripts/inference_wan.py) · [LoRA](https://huggingface.co/6kplus/PhyMotion-CausalForcing-1.3B/tree/1f63f1ac9f178a8880e5df2a325cdd6affc67b82) · [Frozen checkpoint revisions and arguments](config.json)

Run from the repository root. The first invocation downloads the model files to the mounted Hugging Face cache.

```bash
bash tianyi/models/phymotion_causal_forcing/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/phymotion_causal_forcing/swimmer.mp4
python3 evaluation/vbench_t2v/evaluate.py --model phymotion_causal_forcing
```

The archived mean of the 16 VBench dimension scores is **0.726349** across the 15 frozen clips. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)
