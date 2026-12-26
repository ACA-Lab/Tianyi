# Obscura Remova on MetaX C500

Obscura Remova uses LTX-2.3 22B to remove foreground obstructions from video. It takes 97 frames at 1280 × 736 and writes a 25 fps clip. The C500 launcher uses the A100 workflow with eight sampling steps and a tiled BF16 VAE decode. The workflow downloads the base weights and both LoRAs from Hugging Face. [Obscura Remova weights][weights]

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the allocated render node. Put the input video in the repository's `outputs` directory.

~~~sh
tianyi/platforms/MUXI_C500/obscura_remova/run.sh \
  --video /outputs/source.mp4 --seed 42 \
  --prompt 'Remove the window curtains from the foreground.' \
  --output /outputs/obscura_remova.mp4
~~~

The [demo evaluation][evaluation] downloads the author's example video and compares the generated frames against the restoration shown in its lower panel.

~~~sh
python3 -m evaluation.obscura_remova_demo.evaluate_MUXIC500
~~~

[weights]: https://huggingface.co/WepeNerd/Obscura_Remova/tree/907f5d25e0b1d8fcc15936a064fd85b4609e7d2b
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/obscura_remova_demo/README.md
