# LTX 2.3 Transition LoRA on MetaX C500

The transition LoRA animates a reference image with [LTX 2.3 22B Dev][base].
The workflow uses 30 Euler ancestral CFG++ steps with guidance 4 and
decodes video and audio on the CPU. It produces 33 frames at 576 × 320
and 24 fps.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the
allocated render node.
The first run downloads the model, [text encoder][encoder] and [LoRA][lora]
from Hugging Face.

Example input · [bear.jpg](../../../models/ltx23_lora_daddy_transition/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltx23_lora_daddy_transition/run.sh \
  --image /workspace/tianyi/models/ltx23_lora_daddy_transition/bear.jpg \
  --prompt 'A bear turns its head toward the river bank.' \
  --seed 42 --output /outputs/bear.mp4
```

The [VBench I2V evaluation][evaluation] uses the same 15 frozen image–prompt
pairs as A100, checks all 33 frames and averages ten dimensions on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_lora_daddy_transition
```

[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[base]: https://huggingface.co/Lightricks/LTX-2.3/tree/c1521179de480464f366a98a9d9b2acc4cc097b9
[encoder]: https://huggingface.co/Comfy-Org/ltx-2/tree/ccde4ba417d7900669fd56dd292a883cee11ff37
[lora]: https://huggingface.co/Lora-Daddy/LTX2.3-cum-on-face-transition/tree/2ed32d5307c8779858dee932b544efa6bc2c14b0
[evaluation]: ../../../../evaluation/vbench_i2v/README.md
