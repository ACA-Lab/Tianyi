# LatentSync on MetaX C500

LatentSync synchronizes mouth movement in a face video to an audio track. It uses the 256-pixel masked face pipeline with FP16, 20 denoising steps and guidance 1.5. The launcher downloads the [LatentSync weights][weights] and [VAE][vae] from Hugging Face.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE` to the allocated render node. Put the video and audio in the repository's `outputs` directory.

~~~sh
tianyi/platforms/MUXI_C500/latentsync/run.sh \
  --video /outputs/source.mp4 --audio /outputs/speech.wav \
  --seed 42 --output /outputs/synced.mp4
~~~

The [CREMA-D evaluation][evaluation] downloads 100 paired videos and WAV files and scores the results with SyncNet.

~~~sh
python3 -m evaluation.cremad_syncnet.evaluate_MUXIC500
~~~

[weights]: https://huggingface.co/ByteDance/LatentSync/tree/405eda8eab9f65c1a6e0c292a5dee5a08089e2ae
[vae]: https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/cremad_syncnet/README.md
