import pickle
import re
from pathlib import Path

from flask import Flask, request, jsonify, render_template_string

BASE_DIR = Path(__file__).resolve().parent

# Load the trained model and TF-IDF vectorizer
with open(BASE_DIR / "sentiment.pkl", "rb") as file:
    model = pickle.load(file)

with open(BASE_DIR / "vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

app = Flask(__name__)


def clean_text(text):
    """Apply the same preprocessing used during model training."""
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


def predict_sentiment(review):
    cleaned_review = clean_text(review)

    if not cleaned_review:
        raise ValueError("Please enter a valid review.")

    transformed_text = vectorizer.transform([cleaned_review])
    prediction = model.predict(transformed_text)[0]
    return str(prediction)


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    review = ""
    error = None

    if request.method == "POST":
        review = request.form.get("review", "").strip()
        try:
            prediction = predict_sentiment(review)
        except ValueError as exc:
            error = str(exc)

    return render_template_string(
        """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <title>Sentiment Analysis</title>
            <style>
                * { box-sizing: border-box; }
                body {
                    font-family: Arial, sans-serif;
                    background: #f4f6f9;
                    display: flex;
                    justify-content: center;
                    align-items: center;
                    min-height: 100vh;
                    margin: 0;
                    padding: 20px;
                }
                .container {
                    background: white;
                    padding: 32px;
                    border-radius: 12px;
                    width: 100%;
                    max-width: 520px;
                    box-shadow: 0 4px 18px rgba(0,0,0,.09);
                }
                h1 { text-align: center; color: #222; }
                p { color: #555; line-height: 1.5; }
                textarea {
                    width: 100%;
                    min-height: 130px;
                    padding: 12px;
                    border: 1px solid #ccc;
                    border-radius: 8px;
                    font: inherit;
                    resize: vertical;
                }
                button {
                    width: 100%;
                    padding: 13px;
                    margin-top: 14px;
                    background: #2563eb;
                    color: white;
                    border: 0;
                    border-radius: 8px;
                    cursor: pointer;
                    font-size: 16px;
                }
                button:hover { background: #1d4ed8; }
                .result, .error {
                    margin-top: 20px;
                    padding: 14px;
                    border-radius: 8px;
                    text-align: center;
                    overflow-wrap: anywhere;
                }
                .result { background: #eef2ff; color: #1e3a8a; }
                .error { background: #fef2f2; color: #b91c1c; }
            </style>
        </head>
        <body>
            <main class="container">
                <h1>Sentiment Analysis</h1>
                <p>Enter a review below to predict its sentiment.</p>
                <form method="POST">
                    <textarea name="review" placeholder="Type your review here..."
                              required>{{ review }}</textarea>
                    <button type="submit">Analyze Sentiment</button>
                </form>
                {% if prediction is not none %}
                    <div class="result">
                        <strong>Predicted sentiment:</strong>
                        <h2>{{ prediction }}</h2>
                    </div>
                {% endif %}
                {% if error %}
                    <div class="error">{{ error }}</div>
                {% endif %}
            </main>
        </body>
        </html>
        """,
        prediction=prediction,
        review=review,
        error=error,
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    review = data.get("review", "")

    if not isinstance(review, str) or not review.strip():
        return jsonify({"error": "Please provide a valid review."}), 400

    try:
        sentiment = predict_sentiment(review)
        return jsonify({"review": review, "sentiment": sentiment})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
