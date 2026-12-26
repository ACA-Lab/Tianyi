# Qwen2VL-Flux on MetaX C500

Qwen2VL-Flux uses an image and a text instruction to generate a variation. It uses the same BF16 weights, 1024 × 1024 output, 28 steps and guidance 3.5 as the A100 run. The runner offloads the encoders and denoiser to CPU between calls and downloads the pinned weights on first use. [Author code](https://github.com/erwold/qwen2vl-flux/tree/57e049024e9924f9295624c7001d32ce18c4db96) · [Model weights](https://huggingface.co/Djrango/Qwen2vl-Flux/tree/bfd2c8ee3cf808bb62ab6a42c729453c07db9cca)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your C500 render node. Use an `HF_TOKEN` with read access to the model repository. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/qwen2vl_flux/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen2vl_flux/run.sh \
  --image /workspace/tianyi/models/qwen2vl_flux/castle.jpg \
  --prompt 'Render the scene in claymation style.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

With the A100 Judge preprocessing, the 50 archived C500 outputs scored **0.496** against **0.502** on A100. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen2vl_flux
```
