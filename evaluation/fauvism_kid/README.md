# Fauvist still-life KID

The evaluation compares 100 unconditional samples (seeds 42–141) with 11
public-domain or CC0 Fauvist still lifes from Wikimedia Commons, Paris Musées
and the Art Institute of Chicago. The artwork manifest records sources and
checksums. Candidate images were checked for exact and near duplicates
against the 124 HugGAN training images.

The original A100 accelerator run reported **0.04741141635121249** using the unbiased
polynomial KID estimator on ImageNet Inception-v3 pool features. The 2,000
bootstrap resamples give a mean of 0.09430 and a 2.5–97.5 percentile range of
[0.05212, 0.16997]. The reference set is small, so this score is exploratory.

```sh
# NVIDIA A100
python3 evaluation/fauvism_kid/evaluate.py

# MetaX C500 with MUXI_RENDER_DEVICE set to the allocated render node
python3 -m evaluation.fauvism_kid.evaluate_MUXIC500
```

Both launchers score on the CPU. Scoring the archived generations with this
configuration gave KID 0.047376 on A100 and 0.047155 on C500. The scorer downloads
reference images into the run's `references` directory. The
Art Institute of Chicago photograph uses a preserved public snapshot of its
IIIF download.
