# Würstchen Prior on MetaX C500

[Würstchen Prior](https://huggingface.co/warp-ai/wuerstchen-prior) maps a
text prompt to an image embedding. The [decoder](https://huggingface.co/warp-ai/wuerstchen)
and Paella VQGAN turn that embedding into a 512 × 512 image. The
[A100 loader](../../../models/wuerstchen_pipeline.py) downloads both
checkpoints from Hugging Face.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/wuerstchen_prior/run.sh \
  --prompt "A photo of a bench" --seed 42 --output /outputs/bench.png
```

The FP16 prior runs on eight CPU threads for 50 steps at guidance 7.5.
It computes the linear products, timestep scaling and final division in
FP32. The C500 decoder continues with the same CPU generator for 12 steps
at guidance 0.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with
seeds 42–141. Both platforms scored **0.63125**, with 77/80 single-object
and 6/20 two-object images accepted.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wuerstchen_prior
```
