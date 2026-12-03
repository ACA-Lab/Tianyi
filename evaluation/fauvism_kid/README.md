# Fauvist still-life KID

The evaluation compares 100 unconditional samples (seeds 42–141) with 11
public-domain or CC0 Fauvist still lifes from Wikimedia Commons, Paris Musées
and the Art Institute of Chicago. The artwork manifest records sources and
checksums. Candidate images were checked for exact and near duplicates
against the 124 HugGAN training images.

The archived point estimate is **0.04741141635121249** using the unbiased
polynomial KID estimator on ImageNet Inception-v3 pool features. The 2,000
bootstrap resamples give a mean of 0.09430 and a 2.5–97.5 percentile range of
[0.05212, 0.16997]. The reference set is small, so this score is exploratory.

```sh
python3 evaluation/fauvism_kid/evaluate.py
```

Reference images download into `outputs/fastgan_fauvism/references`. The
Art Institute of Chicago photograph uses a preserved public snapshot of its
IIIF download.
