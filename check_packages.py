import sys
print("Python executable:", sys.executable)
print("Python path:", sys.path[:3])

try:
    import fastapi
    print("FastAPI: OK")
except ImportError as e:
    print("FastAPI: NOT FOUND -", e)

try:
    import sklearn
    print("scikit-learn: OK")
except ImportError as e:
    print("scikit-learn: NOT FOUND -", e)

try:
    import pandas
    print("pandas: OK")
except ImportError as e:
    print("pandas: NOT FOUND -", e)

try:
    import nltk
    print("nltk: OK")
except ImportError as e:
    print("nltk: NOT FOUND -", e)