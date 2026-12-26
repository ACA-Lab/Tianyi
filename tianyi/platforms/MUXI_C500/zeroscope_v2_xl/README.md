# Zeroscope v2 XL on MetaX C500

Zeroscope turns a text prompt into a 24-frame clip. The 576w model generates at 576 × 320, then the XL model refines the bicubic-resized frames at 1024 × 576. Both stages use FP16, DPM-Solver and the same CPU seed. The base uses 40 steps and guidance 9, and XL uses 30 steps, guidance 15 and strength 0.7. Both checkpoints download from Hugging Face. [576w weights][base] · [XL weights][xl]

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the allocated render node.

~~~sh
tianyi/platforms/MUXI_C500/zeroscope_v2_xl/run.sh \
  --prompt 'A 3D model of a 1800s victorian house.' --seed 42 \
  --output /outputs/zeroscope_v2_xl.mp4
~~~

The [VBench evaluation][evaluation] uses 100 frozen prompts. ViCLIP overall consistency is the primary metric.

~~~sh
python3 -m evaluation.vbench_t2v_100.evaluate_MUXIC500
~~~

[base]: https://huggingface.co/cerspense/zeroscope_v2_576w/tree/6963642a64dbefa93663d1ecebb4ceda2d9ecb28
[xl]: https://huggingface.co/cerspense/zeroscope_v2_XL/tree/6934ce594c2a8b39eec8bfece9d630a7ec93f642
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/vbench_t2v_100/README.md
