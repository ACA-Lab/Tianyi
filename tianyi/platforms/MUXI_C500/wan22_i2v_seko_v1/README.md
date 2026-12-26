# Wan2.2 I2V Seko V1 on MetaX C500

Seko V1 animates a reference image from a text prompt in four denoising steps.
The first run downloads [Wan2.2-I2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B/tree/206a9ee1b7bfaaf8f7e4d81335650533490646a3)
and the [two Seko V1 LoRAs](https://huggingface.co/lightx2v/Wan2.2-Lightning/tree/18bccf8884ec0a078eed79785eb4ef13ea16ce1e/Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1).
Both platforms use BF16, guidance 1, shift 5 and the same 720p pixel budget.
Each clip contains 81 frames at 16 fps.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the repository root.

Example input · [bear.jpg](../../../models/wan22_i2v_seko_v1/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/wan22_i2v_seko_v1/run.sh \
  --image /workspace/tianyi/models/wan22_i2v_seko_v1/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/seko-v1.mp4
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)
uses the same 15 image–prompt pairs and seeds 42–56 on both platforms.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2v_seko_v1
```
