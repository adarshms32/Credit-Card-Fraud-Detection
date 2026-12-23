
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Get project folder location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load trained model and scaler
model = joblib.load(
    os.path.join(BASE_DIR, "models", "fraud_model.pkl")
)

scaler = joblib.load(
    os.path.join(BASE_DIR, "models", "scaler.pkl")
)

# Required dataset features
FEATURES = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    try:
        # Check uploaded file
        if 'file' not in request.files:
            return render_template(
                "index.html",
                error="Please upload a CSV file."
            )

        file = request.files['file']

        if file.filename == '':
            return render_template(
                "index.html",
                error="No file selected."
            )

        if not file.filename.lower().endswith('.csv'):
            return render_template(
                "index.html",
                error="Please upload a CSV file."
            )

        # Read CSV file
        data = pd.read_csv(file)

        # Check required columns
        missing = [
            col for col in FEATURES
            if col not in data.columns
        ]

        if missing:
            return render_template(
                "index.html",
                error=f"Missing columns: {', '.join(missing)}"
            )

        # Select features in correct order
        X = data[FEATURES].copy()

        # Check invalid values
        if X.isnull().any().any():
            raise ValueError("CSV contains missing values.")

        if not X.select_dtypes(include='number').shape[1] == 30:
            raise ValueError("All 30 features must be numerical.")

        if not (X.dtypes.apply(
            lambda dtype: pd.api.types.is_numeric_dtype(dtype)
        )).all():
            raise ValueError("All features must be numerical.")

        if not X.map(lambda value: pd.notna(value) and abs(value) != float('inf')).all().all():
            raise ValueError("CSV contains invalid numerical values.")

        # Apply the same scaling used during training
        X[['Time', 'Amount']] = scaler.transform(
            X[['Time', 'Amount']]
        )

        # Predict transactions
        predictions = model.predict(X)

        probabilities = model.predict_proba(X)[:, 1]

        results = []

        for prediction, probability in zip(
            predictions, probabilities
        ):

            status = (
                "Fraudulent"
                if prediction == 1
                else "Legitimate"
            )

            results.append({
                "status": status,
                "probability": round(
                    float(probability) * 100, 2
                )
            })

        fraud_count = int(sum(predictions == 1))

        legitimate_count = int(sum(predictions == 0))

        return render_template(
            "index.html",
            results=results,
            total=len(results),
            fraud_count=fraud_count,
            legitimate_count=legitimate_count
        )

    except Exception as e:

        return render_template(
            "index.html",
            error=str(e)
        )


if __name__ == '__main__':
    app.run(debug=True)
