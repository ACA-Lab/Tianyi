# Cosmos Predict2 14B Text2Image

The archived A100 recipe places the denoiser and VAE on the first GPU and the T5 encoder on the second. The loader downloads the frozen [ModelScope release](https://modelscope.cn/models/nv-community/Cosmos-Predict2-14B-Text2Image) with weights matching the [NVIDIA release](https://huggingface.co/nvidia/Cosmos-Predict2-14B-Text2Image). The archived benchmark checker passes prompts and frames through unchanged.

```bash
tianyi/models/cosmos_predict2_14b_t2i/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png

python -m evaluation.geneval.evaluate --model cosmos_predict2_14b_t2i
```

The separate GenEval entry point runs the same 100 prompts and scores the resulting images. The archived score was **1.0** across 80 single-object and 20 two-object prompts.
