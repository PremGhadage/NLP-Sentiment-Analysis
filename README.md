# NLP-Sentiment-Analysis

This project serves a trained sentiment classifier and its TF-IDF vectorizer with Flask.

## Files

- `app.py` — Flask web application and `/predict` JSON endpoint
- `sentiment.pkl` — trained classifier (add your original file)
- `vectorizer.pkl` — fitted TF-IDF vectorizer (add your original file)
- `requirements.txt` — Python dependencies
- `api/index.py` and `vercel.json` — Vercel serverless entry point and routing

## Run locally

1. Put `sentiment.pkl` and `vectorizer.pkl` in this folder beside `app.py`.
2. Install dependencies: `pip install -r requirements.txt`
3. Start the app: `python app.py`
4. Open `http://127.0.0.1:5000`.

## Render

Create a new Web Service connected to this repository.

- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:app`

## Vercel

Import the repository into Vercel and deploy. The `api/index.py` and `vercel.json` files configure the Flask app as a Python serverless function.

## API test

Send a POST request to `/predict` with JSON:

```json
{"review": "This movie was amazing!"}
```

The response includes the predicted class as stored by the model.

## Important

The preprocessing in `clean_text()` must match the preprocessing used when training the model. The dependency versions should be compatible with the environment used to create the pickle files. Only load pickle files you trust.
