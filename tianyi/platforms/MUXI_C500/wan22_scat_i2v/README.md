# Wan 2.2 Scat I2V on MetaX C500

Wan 2.2 Scat animates a reference image with separate high- and low-noise
LoRAs, each applied at strength 1.0. It uses BF16 sampling with eight
UniPC steps, guidance 5 and flow shift 4. Each clip has nine frames at
448 × 256 and 8 fps.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the
allocated render node. The first run downloads the [Wan base model][base]
and both [LoRAs][adapters] from Hugging Face.

Example input · [bear.jpg](../../../models/wan22_scat_i2v/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/wan22_scat_i2v/run.sh \
  --image /workspace/tianyi/models/wan22_scat_i2v/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

The [VBench I2V evaluation][evaluation] uses the same 15 reference
images and prompts as A100. The CPU scorer averaged 0.745735 on C500
and 0.765891 on A100 across ten dimensions.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_scat_i2v
```

[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[base]: https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers/tree/596658fd9ca6b7b71d5057529bbf319ecbc61d74
[adapters]: https://huggingface.co/obsxrver/wan2.2-i2v-scat/tree/bb69bcfa78357408904ed820413bb286fff559f4
[evaluation]: ../../../../evaluation/vbench_i2v/README.md
