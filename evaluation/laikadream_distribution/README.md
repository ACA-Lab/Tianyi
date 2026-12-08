# LaikaDream dog image distribution

Generate 100 images with seeds 42–141 and evaluate them against 35 Wikimedia Commons dog crops. The evaluator downloads the public thumbnails and applies the recorded crop coordinates. Source pages, authors, licenses, and crop coordinates are in the [reference manifest](references.json).

On A100:

```sh
python3 -m evaluation.laikadream_distribution.evaluate
```

On MetaX C500, build the [shared image](../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
python3 -m evaluation.laikadream_distribution.evaluate_MUXIC500
```

Wikimedia serves a recompressed thumbnail for crop 002. Both platforms use the public thumbnail by default. Pass `--archived-crop` with the original 002.png to reproduce the archived reference pixels. The small reference set is concentrated in dog events, so the Clean-FID and KID describe this subset.
