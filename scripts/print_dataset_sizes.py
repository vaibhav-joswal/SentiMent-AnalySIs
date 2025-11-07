"""
Print dataset split sizes for common sentiment datasets.

This script uses the Hugging Face `datasets` library to report the
number of examples in each split for a few datasets. It prints counts
and a short summary. Running it will download dataset metadata and may
download dataset files (depending on cache state).

Run (Windows cmd.exe):
    python scripts\print_dataset_sizes.py
"""

from datasets import load_dataset

DATASETS = [
    ("imdb", "IMDb (movie reviews, 50k)") ,
    ("amazon_polarity", "Amazon Polarity (product reviews, multi-million)") ,
    ("yelp_polarity", "Yelp Polarity (business reviews)") ,
    ("sentiment140", "Sentiment140 (Twitter, ~1.6M)") ,
]


def print_sizes(name, desc):
    try:
        print(f"\nLoading: {name} — {desc}")
        ds = load_dataset(name)
        for split, data in ds.items():
            try:
                count = len(data)
            except Exception:
                count = getattr(data, 'num_rows', 'unknown')
            print(f"  {split}: {count:,}")
    except Exception as e:
        print(f"  Could not load {name}: {e}")


def main():
    print("This will fetch dataset metadata and may download dataset files.\n")
    for name, desc in DATASETS:
        print_sizes(name, desc)


if __name__ == '__main__':
    main()
