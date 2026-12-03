# NextStep-1-Large

StepFun’s autoregressive image generator uses BF16 and SDPA on one A100 per inference process. The archived GenEval run used 512 × 512 images, 28 flow steps per image token, CFG 7.5 and the publisher’s prompt conditioning. The pipeline seeds its own random state from each request’s integer seed. [Model and source](https://huggingface.co/stepfun-ai/NextStep-1-Large/tree/97dd0b9e097f60e39e3ce3bbac1a3343a09547cd)

```sh
bash tianyi/models/nextstep_1_large/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The A100 runtime uses Python 3.11.16, PyTorch 2.5.1 with CUDA 12.4, Diffusers 0.34.0 and Transformers 4.55.0. Run `M001961-t2i-05` accepted 79/80 single-object and 15/20 two-object images for a GenEval100 score of **0.86875**. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model nextstep_1_large
```
