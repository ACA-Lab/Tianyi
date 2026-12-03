# ISS075 layer reconstruction

Each of the ten NASA/JSC ISS075 photographs is passed to the model at its original size and aspect ratio. Seeds run from 42 to 51. The scorer resizes the original with Lanczos to the model's 640² target area, with dimensions rounded to multiples of 32. It alpha-composites layers 00–03 in that order and flattens the result over black. [NASA photographs](../nasa_iss075_sr/photos.json)

The primary metric is mean RGB absolute error divided by 255, averaged first within each image and then over all ten. Auxiliary results are PSNR **24.239880 dB**, Gaussian 11 × 11 RGB SSIM **0.805757** and normalized MAE over a white background **0.046008**. SSIM uses σ = 1.5, reflected borders, sample covariance and full-image averaging.
