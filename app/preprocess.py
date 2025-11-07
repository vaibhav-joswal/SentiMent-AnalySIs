"""
Text Preprocessing Module
--------------------------
This module handles all text cleaning and preprocessing tasks
before feeding the data to the ML model.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (run once)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)


class TextPreprocessor:
    """
    A class to handle text preprocessing operations
    """
    
    def __init__(self):
        # Initialize stopwords and lemmatizer
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            # Provide a clear message if automatic NLTK download failed
            raise LookupError(
                "NLTK 'stopwords' resource not found and automatic download failed. "
                "Please run: python -m nltk.downloader stopwords wordnet punkt"
            )
        self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text):
        """
        Clean and preprocess a single text input
        
        Steps:
        1. Convert to lowercase
        2. Remove special characters and numbers
        3. Remove extra whitespace
        4. Remove stopwords
        5. Lemmatize words
        
        Args:
            text (str): Input text to clean
            
        Returns:
            str: Cleaned and preprocessed text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and numbers, keep only letters and spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize (split into words)
        words = text.split()
        
        # Remove stopwords and lemmatize
        words = [
            self.lemmatizer.lemmatize(word) 
            for word in words 
            if word not in self.stop_words
        ]
        
        # Join words back into a single string
        cleaned_text = ' '.join(words)
        
        return cleaned_text
    
    def preprocess_batch(self, texts):
        """
        Preprocess a batch of texts
        
        Args:
            texts (list): List of text strings
            
        Returns:
            list: List of cleaned text strings
        """
        return [self.clean_text(text) for text in texts]


# Create a global instance for easy import
preprocessor = TextPreprocessor()