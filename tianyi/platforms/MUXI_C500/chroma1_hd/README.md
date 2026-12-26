# Chroma1 HD on MetaX C500

Chroma1 HD generates images from text using a T5 encoder and a diffusion transformer.
The [A100 loader](../../../models/chroma1_hd/infer.py) downloads
the [published weights](https://huggingface.co/lodestones/Chroma1-HD/tree/0e0c60ece1e82b17cb7f77342d765ba5024c40c0) on first use.
The first card runs the FP16 transformer and VAE. The second runs T5.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICES` to the two allocated render nodes, separated by a comma.
The runner uses a CPU generator and produces a 512 × 512 image in 50 FlowMatch Euler steps with guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/chroma1_hd/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with seeds 42–141. The evaluator reports the mean of single-object and
two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chroma1_hd
```
