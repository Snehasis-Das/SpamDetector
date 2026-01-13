# pipelines/prepare_data.py

from src import prepare_data


def main():
    """
    One-time data preparation pipeline.

    - Reads raw CSV
    - Cleans text
    - Splits train/test
    - Fits vectorizer
    - Saves vectorized tensors + vectorizer
    """
    prepare_data()


if __name__ == "__main__":
    main()
