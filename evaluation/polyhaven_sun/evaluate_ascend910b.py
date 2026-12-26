from evaluation.imgedit.evaluate import main

if __name__ == "__main__":
    main(
        benchmark="polyhaven_sun",
        ascend=True,
        prepare_module="evaluation.polyhaven_sun.prepare_ascend910b",
    )
