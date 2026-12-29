# TencentARC T2I Adapter PiDiNet SDXL on Ascend 910B

Save a photo as `outputs/reference.jpg`. The first run downloads [PiDiNet](https://huggingface.co/lllyasviel/Annotators/blob/982e7edaec38759d914a963c48c4726685de7d96/table5_pidinet.pth), the [sketch adapter](https://huggingface.co/TencentARC/t2i-adapter-sketch-sdxl-1.0/tree/cc3c4e3362296c6825c370b83838306723ece983) and [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c).

```bash
bash tianyi/platforms/Ascend_910B/t2i_adapter_pidinet_sdxl/run.sh \
    --image /outputs/reference.jpg --prompt "a photo of a bench" \
    --seed 42 --output /outputs/bench.png
```

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model t2i_adapter_pidinet_sdxl
```

GenEval downloads the [COCO val2014](https://cocodataset.org/#download) reference photos. On the first 100 prompts, SDXL scored **0.6125** on 910B and **0.6375** on A100.
