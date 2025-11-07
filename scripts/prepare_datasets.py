"""
Lightweight Dataset Preparation Script
--------------------------------------
Downloads small samples of IMDb and Amazon Polarity datasets using Hugging Face,
then saves lightweight CSVs in the `data/` folder.

Perfect for beginners or low-end machines.

Run (Windows cmd):
    python scripts\prepare_datasets_small.py
"""

import os
import argparse
from datasets import load_dataset
import pandas as pd


def ensure_data_dir(path):
    os.makedirs(path, exist_ok=True)


def save_dataframe(df, path):
    df.to_csv(path, index=False)
    print(f"✅ Saved: {path} ({len(df):,} rows)")


def main(amazon_sample, imdb_sample, combined_out):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, 'data')
    ensure_data_dir(data_dir)

    # 1️⃣ IMDb dataset (movie reviews)
    print("\n📥 Downloading IMDb dataset (small sample)...")
    imdb = load_dataset('imdb')
    imdb_train = pd.DataFrame(imdb['train']).sample(n=min(imdb_sample, len(imdb['train'])), random_state=42)
    imdb_test = pd.DataFrame(imdb['test']).sample(n=min(imdb_sample // 2, len(imdb['test'])), random_state=42)

    save_dataframe(imdb_train[['text', 'label']], os.path.join(data_dir, f'imdb_train_small.csv'))
    save_dataframe(imdb_test[['text', 'label']], os.path.join(data_dir, f'imdb_test_small.csv'))

    # 2️⃣ Amazon Polarity dataset (product reviews)
    print("\n📥 Downloading Amazon Polarity dataset (small sample)...")
    amazon = load_dataset('amazon_polarity')
    amazon_train = pd.DataFrame(amazon['train']).sample(n=min(amazon_sample, len(amazon['train'])), random_state=42)
    amazon_train = amazon_train.rename(columns={'content': 'text'}) if 'content' in amazon_train.columns else amazon_train

    save_dataframe(amazon_train[['text', 'label']], os.path.join(data_dir, f'amazon_train_small.csv'))

    # 3️⃣ Combine both datasets
    combined_path = os.path.join(data_dir, combined_out)
    print(f"\n🧩 Creating combined dataset at: {combined_path}")

    imdb_train['domain'] = 'movie'
    amazon_train['domain'] = 'product'

    combined_df = pd.concat([imdb_train, amazon_train], ignore_index=True).sample(frac=1, random_state=42)
    combined_df = combined_df[['text', 'label', 'domain']]

    save_dataframe(combined_df, combined_path)
    print(f"🎉 Combined dataset rows: {len(combined_df):,}")
    print("\n✅ Done! You can now train your model on a lightweight dataset.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare small sample datasets (IMDb + Amazon)')
    parser.add_argument('--amazon-sample', type=int, default=5000,
                        help='Number of rows from Amazon Polarity (default: 5000)')
    parser.add_argument('--imdb-sample', type=int, default=2000,
                        help='Number of rows from IMDb train/test (default: 2000)')
    parser.add_argument('--combined-out', type=str, default='combined_small_reviews.csv',
                        help='Output filename for combined dataset inside data/')
    args = parser.parse_args()

    main(amazon_sample=args.amazon_sample, imdb_sample=args.imdb_sample, combined_out=args.combined_out)
