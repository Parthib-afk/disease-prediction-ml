from flask import Flask, render_template, request
import joblib
import numpy as np
import os

# Get current folder path
base_dir = os.path.dirname(os.path.abspath(__file__))

# Tell Flask exactly where templates folder is
app = Flask(__name__, template_folder=os.path.join(base_dir, "templates"))

# Load trained model
model = joblib.load(os.path.join(base_dir, "model.pkl"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    fever = int(request.form["fever"])
    cough = int(request.form["cough"])
    headache = int(request.form["headache"])
    fatigue = int(request.form["fatigue"])
    nausea = int(request.form["nausea"])

    features = np.array([[fever, cough, headache, fatigue, nausea]])
    prediction = model.predict(features)[0]

    return render_template("index.html", prediction_text=f"Predicted Disease: {prediction}")

if __name__ == "__main__":
    app.run(debug=True)