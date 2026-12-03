# i1-3B

i1-3B uses the Princeton team's native PyTorch image sampler. The evaluated checkpoint runs at 1024 × 1024 in BF16 on one A100 per inference process. It uses 250 denoising steps, guidance 12, CFG rescale 1 and a timestep shift of 0.3. The sampler receives the original prompt and initializes CUDA noise from the request seed. [Checkpoint](https://huggingface.co/zlab-princeton/i1-3B/tree/f03a54b80943c44c08870bdc9e30365e976a2129) · [Author sampler](https://github.com/zlab-princeton/i1/tree/64bf508a99970ab478ea2b605f2be15de7170da7/torch_inference)

Accept the Hugging Face access terms for [T5Gemma](https://huggingface.co/google/t5gemma-2b-2b-ul2-it) and [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev), then authenticate before running.

```sh
bash tianyi/models/i1_3b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Run `M002344-t2i-02` accepted 24/80 single-object and 0/20 two-object images for a GenEval100 score of **0.15**. The inference image uses Python 3.11.16, PyTorch 2.6 with CUDA 12.4, Diffusers 0.35.1 and Transformers 4.57.1. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model i1_3b
```
