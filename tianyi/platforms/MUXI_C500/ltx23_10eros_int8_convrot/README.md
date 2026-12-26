# 10Eros v1.4 INT8 ConvRot on MetaX C500

10Eros animates a reference image and generates audio with LTX-2.3.
It uses the INT8 ConvRot checkpoint, 30 Euler ancestral CFG++ steps
and guidance 4. The reference image conditions the first frame at
strength 0.7. The workflow produces 65 frames at 576 × 576 and 24 fps.

The [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
includes the INT8 loader and LTXVideo nodes. The launcher downloads the
[10Eros weights](https://huggingface.co/CornLogic/10EROS_1.4_Int8_ConvRot/tree/58411c00a3a589ed49434d871f2078b0dd9e9ac3),
[LTX-2.3 base checkpoint](https://huggingface.co/Lightricks/LTX-2.3/tree/7caa482d5cd10a2eae6b34cb48f093ebc45a263e)
and [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2/tree/ccde4ba417d7900669fd56dd292a883cee11ff37/split_files/text_encoders)
from Hugging Face. Set `MUXI_RENDER_DEVICE` to the allocated card's render node.

Example input · [bear.jpg](../../../models/ltx23_10eros_int8_convrot/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltx23_10eros_int8_convrot/run.sh \
  --image /workspace/tianyi/models/ltx23_10eros_int8_convrot/bear.jpg \
  --prompt 'A bear fishing in a stream' \
  --seed 42 --output /outputs/10eros.mp4
```

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) uses the same
15 image and prompt pairs at seeds 42–56 as the A100 run. It checks all
65 frames and averages the ten dimension scores on CPU. The paired
scores were 0.77649 on C500 and 0.79591 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_10eros_int8_convrot
```
