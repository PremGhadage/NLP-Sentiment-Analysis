


import pickle
import warnings
from sklearn.exceptions import InconsistentVersionWarning

for filename in ["sentiment.pkl", "vectorizer.pkl"]:
    print(f"\n--- {filename} ---")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        with open(filename, "rb") as f:
            obj = pickle.load(f)

    for warning in caught:
        if issubclass(warning.category, InconsistentVersionWarning):
            print(warning.message)

    print("Loaded:", type(obj).__name__)


