# Sentiment Analysis API

A machine learning-powered sentiment analysis service that classifies text as positive or negative. Built with FastAPI, scikit-learn, and NLTK.

## Features

- 🤖 Machine Learning-based sentiment classification
- 🚀 FastAPI REST API and web interface
- 📊 Support for both movie and product reviews
- 🔄 Automatic text preprocessing and cleaning
- 📈 Model training with custom datasets
- 🎯 81.64% accuracy on test set

## Tech Stack

- **Backend**: FastAPI, Python 3.x
- **ML/NLP**: scikit-learn, NLTK
- **Data Processing**: pandas, Hugging Face datasets
- **Web**: Jinja2 templates, HTML/CSS
- **Documentation**: OpenAPI/Swagger

## Project Structure

```
sentiment_api/
├── app/                    # FastAPI application
│   ├── __init__.py
│   ├── main.py            # API endpoints
│   ├── preprocess.py      # Text preprocessing
│   └── templates/         # HTML templates
├── data/                  # Training data
│   ├── reviews.csv        # Base dataset
│   └── combined_small_reviews.csv  # Combined IMDb + Amazon
├── model/                 # Saved model artifacts
│   ├── model.pkl         # Trained classifier
│   └── tfidf.pkl         # TF-IDF vectorizer
├── scripts/              # Utility scripts
│   └── prepare_datasets.py # Dataset preparation
├── train_model.py        # Model training script
└── requirements.txt      # Python dependencies
```

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download and prepare training data (IMDb + Amazon reviews):
```bash
# Default: 5000 Amazon + 2000 IMDb samples
python scripts/prepare_datasets.py

# Optional: Adjust sample sizes
python scripts/prepare_datasets.py --amazon-sample 10000 --imdb-sample 5000
```

3. Train the model:
```bash
# Train on combined dataset
python train_model.py --data-path data/combined_small_reviews.csv

# Or use original small dataset
python train_model.py
```

4. Start the API server:
```bash
uvicorn app.main:app --reload
```

5. Access the application:
- Web UI: http://localhost:8000
- API docs: http://localhost:8000/docs
- Health check: http://localhost:8000/health

## API Endpoints

### Web Interface
- `GET /` - Home page with sentiment analysis form

### REST API
- `POST /predict` - Analyze sentiment (JSON input)
- `POST /analyze` - Form-based analysis
- `GET /health` - Service health check
- `GET /stats` - Model statistics

### Example API Request
```python
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={"text": "This product is amazing!"}
)
print(response.json())
```

## Model Details

- **Algorithm**: Logistic Regression
- **Features**: TF-IDF (top 5000 features)
- **Training Data**: 
  - Combined IMDb movie reviews and Amazon product reviews
  - 7,000 total samples (balanced positive/negative)
  - 80/20 train/test split
- **Performance**:
  - Accuracy: 81.64%
  - Balanced precision/recall across classes

## Development

### Training Custom Models

1. Prepare your dataset:
- CSV format with columns: text, label (0=negative, 1=positive)
- Or use the data preparation script:
```bash
python scripts/prepare_datasets.py --help
```

2. Train the model:
```bash
python train_model.py --data-path your_dataset.csv
```

### Model Architecture

1. **Preprocessing** (`app/preprocess.py`):
   - Lowercase conversion
   - Special character removal
   - Stopword removal
   - Lemmatization

2. **Feature Extraction**:
   - TF-IDF vectorization
   - Top 5000 features
   - Unigrams and bigrams

3. **Classification**:
   - Logistic Regression
   - Class weight balancing
   - Probability calibration

## Contributing

1. Clone the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

MIT License - feel free to use this project for learning, modification, and distribution.
