"""Use the same GSO fixtures, sampling settings and mesh scorer as A100."""

from tianyi.platforms.MLU_590.wala_sv_1b.infer import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    from evaluation.gso_wala.evaluate import main

    main()
