# Bernini-R-S2V

Example inputs · [portrait.jpg](portrait.jpg) · [portrait-speaker-mask.png](portrait-speaker-mask.png) · [sample-speech.wav](sample-speech.wav)

```sh
tianyi/models/bernini_r_s2v/run.sh --image /workspace/tianyi/models/bernini_r_s2v/portrait.jpg --mask /workspace/tianyi/models/bernini_r_s2v/portrait-speaker-mask.png --audio /workspace/tianyi/models/bernini_r_s2v/sample-speech.wav --output /outputs/bernini.mp4
python3 -m evaluation.bernini_s2v_vbench.evaluate
```

The FP16 workflow uses a portrait, an RGBA speaker mask and a speech clip. It generates 81 frames at 720 × 480 and 24 fps, with two denoising steps on each of the high- and low-noise models. The evaluator reconstructs the original demo inputs and scores the resulting clip on an A100.

The archived single-clip VBench quality proxy was **0.5324375319540858**. It covers nine dimensions. The demo supplies no action class or paired ground truth for lip synchronization. [Author node, weights and demo assets](https://huggingface.co/rzgar/Bernini-R-S2V/tree/94a67b44b54ed512a8b0eb44ac8ec1f088ea2336)
