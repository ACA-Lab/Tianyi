# IC-Custom on MetaX C500

IC-Custom uses a reference image and an instruction to place the subject into a
new scene. Its position-free route sizes a blank target from the reference. It
uses BF16 denoising with 30 steps, guidance 40 and true CFG 3, then decodes the
image in FP32 on CPU. C500 processes large VAE attention queries in blocks.

Accept the Hugging Face terms for FLUX.1 Fill and Redux and set `HF_TOKEN`.
The launcher downloads the checkpoints on first use.
[Author code](https://github.com/TencentARC/IC-Custom/tree/660fd76463651420633c822ac117df0c9d55a31a) ·
[IC-Custom weights](https://huggingface.co/TencentARC/IC-Custom/tree/bdf818a39c045bfedacf8d12d97d99a291860ee8)

Example input · [mug.png](../../../models/ic_custom/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/ic_custom/run.sh \
  --image /workspace/tianyi/models/ic_custom/mug.png \
  --prompt 'Place the object on a wooden table in a sunny room.' \
  --seed 42 --output /outputs/custom.png
```

The [ImgEdit evaluation](../../../../evaluation/imgedit/) uses the same 50
source images, instructions and seeds as A100. The accepted scores were 0.500
on C500 and 0.502 on A100.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ic_custom
```
