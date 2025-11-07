"""
Model Training Script
---------------------
This script trains the sentiment analysis model and saves it for later use.

Run this script first before starting the FastAPI app:
    python train_model.py
"""

import os
import sys
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from app.preprocess import preprocessor


def train_sentiment_model(data_path=None):
    """
    Train the sentiment analysis model and save it
    """
    print("🚀 Starting model training process...")
    
    # Ensure we're running from the project root so relative paths resolve
    PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
    if PROJECT_DIR not in sys.path:
        sys.path.insert(0, PROJECT_DIR)
    os.chdir(PROJECT_DIR)

    # Step 1: Load the dataset
    print("\n📊 Loading dataset...")
    if data_path is None:
        data_path = os.path.join(PROJECT_DIR, 'data', 'reviews.csv')
    else:
        # support relative paths from project root
        data_path = os.path.join(PROJECT_DIR, data_path) if not os.path.isabs(data_path) else data_path

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at {data_path}. Run dataset prep first or pass --data-path to the script.")
    data = pd.read_csv(data_path)

    # Normalize common column names: accept 'text' or 'content' for text; accept 'label' (numeric) or 'sentiment' (string)
    if 'text' not in data.columns and 'content' in data.columns:
        data = data.rename(columns={'content': 'text'})

    if 'sentiment' not in data.columns:
        if 'label' in data.columns:
            # If numeric labels, map common conventions to string sentiments
            if pd.api.types.is_integer_dtype(data['label']):
                mapping = {0: 'negative', 1: 'positive', 2: 'neutral'}
                data['sentiment'] = data['label'].map(lambda x: mapping.get(int(x), str(x)))
            else:
                data['sentiment'] = data['label']
        else:
            raise ValueError("Dataset must contain a 'text' column and either 'sentiment' or 'label' column")
    print(f"✅ Loaded {len(data)} reviews from {data_path}")
    print(f"   Sentiment distribution:\n{data['sentiment'].value_counts()}")
    
    # Step 2: Preprocess the text data
    print("\n🧹 Preprocessing text data...")
    data['cleaned_text'] = preprocessor.preprocess_batch(data['text'].values)
    
    # Step 3: Split data into features (X) and labels (y)
    X = data['cleaned_text']
    y = data['sentiment']
    
    # Step 4: Split into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"✅ Training samples: {len(X_train)}")
    print(f"✅ Testing samples: {len(X_test)}")
    
    # Step 5: Create TF-IDF Vectorizer
    print("\n🔤 Creating TF-IDF vectorizer...")
    tfidf = TfidfVectorizer(
        max_features=5000,      # Use top 5000 words
        ngram_range=(1, 2),     # Use unigrams and bigrams
        min_df=2                # Ignore words that appear in less than 2 documents
    )
    
    # Fit and transform the training data
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    print(f"✅ Vocabulary size: {len(tfidf.vocabulary_)}")
    
    # Step 6: Train Random Forest model
    print("\n🤖 Training Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=100,        # Number of trees
        max_depth=None,          # Maximum depth of trees
        random_state=42,
        class_weight='balanced', # Handle class imbalance
        n_jobs=-1               # Use all CPU cores
    )
    model.fit(X_train_tfidf, y_train)
    print("✅ Model trained successfully!")
    
    # Step 7: Evaluate the model
    print("\n📈 Evaluating model performance...")
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n🎯 Accuracy: {accuracy:.2%}")
    print("\n📊 Detailed Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Step 8: Save the model and vectorizer
    print("\n💾 Saving model and vectorizer...")
    
    # Create model directory if it doesn't exist
    model_dir = os.path.join(PROJECT_DIR, 'model')
    os.makedirs(model_dir, exist_ok=True)

    # Save the trained model
    model_path = os.path.join(model_dir, 'model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"✅ Model saved to '{model_path}'")

    # Save the TF-IDF vectorizer
    tfidf_path = os.path.join(model_dir, 'tfidf.pkl')
    with open(tfidf_path, 'wb') as f:
        pickle.dump(tfidf, f)
    print(f"✅ TF-IDF vectorizer saved to '{tfidf_path}'")
    
    # Step 9: Test with sample predictions
    print("\n🧪 Testing with sample predictions...")
    test_texts = [
        "This is absolutely amazing! I love it!",
        "Terrible product, waste of money.",
        "It's okay, nothing special."
    ]
    
    for text in test_texts:
        cleaned = preprocessor.clean_text(text)
        vectorized = tfidf.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        probability = model.predict_proba(vectorized)[0]
        confidence = max(probability) * 100

        print(f"\nText: '{text}'")
        print(f"Prediction: {prediction.upper()} (confidence: {confidence:.1f}%)")
    
    print("\n✨ Training complete! You can now run the FastAPI app.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train sentiment model')
    parser.add_argument('--data-path', type=str, default=None,
                        help='Path to CSV dataset (relative to project root) — default: data/reviews.csv')
    args = parser.parse_args()

    train_sentiment_model(data_path=args.data_path)