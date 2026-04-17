from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd

app = Flask(__name__)
CORS(app)

# load model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return "API is running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        print("Received:", data)

        # convert to dataframe (IMPORTANT: model expects dataframe)
        df = pd.DataFrame([data])

        # prediction
        prediction = model.predict(df)[0]

        # probability (safe check)
        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(df)[0][1]
        else:
            probability = 0.0

        return jsonify({
            "prediction": int(prediction),
            "probability": float(probability)
        })

    except Exception as e:
        print("ERROR:", str(e))
        return jsonify({
            "error": str(e),
            "prediction": 0,
            "probability": 0.0
        })

if __name__ == "__main__":
    app.run(debug=True)