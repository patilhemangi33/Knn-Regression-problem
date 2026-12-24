import os
import joblib
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Load trained model
model = joblib.load("knnregression.pkl")

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>House Price Prediction</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>
        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            padding: 30px 15px;
            font-family: Arial, sans-serif;
            background: linear-gradient(135deg, #e3eeff, #f5f7fb);
            color: #222;
        }

        .container {
            max-width: 750px;
            margin: auto;
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 5px 25px rgba(0,0,0,0.1);
        }

        h1 {
            text-align: center;
            color: #2456b8;
        }

        .subtitle {
            text-align: center;
            color: #777;
            margin-bottom: 25px;
        }

        .form-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 18px;
        }

        label {
            display: block;
            font-weight: bold;
            margin-bottom: 7px;
        }

        input {
            width: 100%;
            padding: 12px;
            border: 1px solid #ccc;
            border-radius: 7px;
            font-size: 15px;
        }

        input:focus {
            outline: none;
            border-color: #2456b8;
        }

        button {
            width: 100%;
            margin-top: 25px;
            padding: 14px;
            background: #2456b8;
            color: white;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            font-weight: bold;
            cursor: pointer;
        }

        button:hover {
            background: #173f91;
        }

        .result {
            margin-top: 25px;
            padding: 20px;
            background: #e8f7ed;
            border-radius: 10px;
            text-align: center;
        }

        .result h2 {
            color: #16733a;
        }

        .error {
            color: red;
            text-align: center;
            margin-top: 15px;
        }

        @media(max-width: 600px) {
            .form-grid {
                grid-template-columns: 1fr;
            }

            .container {
                padding: 20px;
            }
        }
    </style>
</head>

<body>

<div class="container">

    <h1>House Price Prediction</h1>

    <p class="subtitle">
        KNN Regression Machine Learning Model
    </p>

    <form method="POST">

        <div class="form-grid">

            <div>
                <label>Square Footage</label>
                <input type="number" name="square_footage"
                       step="any" required>
            </div>

            <div>
                <label>Number of Bedrooms</label>
                <input type="number" name="bedrooms"
                       required>
            </div>

            <div>
                <label>Number of Bathrooms</label>
                <input type="number" name="bathrooms"
                       required>
            </div>

            <div>
                <label>Year Built</label>
                <input type="number" name="year_built"
                       required>
            </div>

            <div>
                <label>Lot Size</label>
                <input type="number" name="lot_size"
                       step="any" required>
            </div>

            <div>
                <label>Garage Size</label>
                <input type="number" name="garage_size"
                       required>
            </div>

            <div>
                <label>Neighborhood Quality</label>
                <input type="number" name="neighborhood_quality"
                       min="1" max="10" required>
            </div>

        </div>

        <button type="submit">
            Predict House Price
        </button>

    </form>

    {% if prediction is not none %}
        <div class="result">
            <h2>Predicted House Price</h2>
            <h1>{{ prediction }}</h1>
        </div>
    {% endif %}

    {% if error %}
        <p class="error">{{ error }}</p>
    {% endif %}

</div>

</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    if request.method == "POST":

        try:
            features = [
                float(request.form["square_footage"]),
                float(request.form["bedrooms"]),
                float(request.form["bathrooms"]),
                float(request.form["year_built"]),
                float(request.form["lot_size"]),
                float(request.form["garage_size"]),
                float(request.form["neighborhood_quality"])
            ]

            if not np.all(np.isfinite(features)):
                raise ValueError("Enter valid numeric values.")

            result = model.predict([features])[0]

            prediction = f"{result:,.2f}"

        except Exception:
            error = "Invalid input or prediction error. Please try again."

    return render_template_string(
        HTML,
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )