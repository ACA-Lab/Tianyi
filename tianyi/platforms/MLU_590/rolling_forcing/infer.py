"""Start a fresh RollingForcing sampler for each prompt on MLU590."""

from tianyi.models.rolling_forcing.infer import main

if __name__ == "__main__":
    main(per_prompt=True)
