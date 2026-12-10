# THUDM CogVideoX-5B I2V

Generate a 49-frame clip at 720 × 480 and 8 fps on one A100. The frozen loader resized each RGB source with Lanczos. It loaded the checkpoint in BF16, copied file-backed CPU tensors into memory, enabled model CPU offload and sliced the VAE. Sampling used 50 DDIM steps, guidance scale 6 and a CUDA generator. [Publisher checkpoint](https://huggingface.co/zai-org/CogVideoX-5b-I2V/tree/a6f0f4858a8395e7429d82493864ce92bf73af11) · [Generation settings](config.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/thudm_cogvideox_5b_i2v/run.sh --image /workspace/tianyi/models/thudm_cogvideox_5b_i2v/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/thudm_cogvideox_5b_i2v/sample.mp4
```

All 15 archived videos decoded successfully. The mean of the ten VBench image-to-video dimensions was **0.86897**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model thudm_cogvideox_5b_i2v
```
