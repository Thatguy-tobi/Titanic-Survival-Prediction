import os
import pickle
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# Load the saved model and scaler
MODEL_PATH = os.path.join('model', 'titanic_survival_model.pkl')
with open(MODEL_PATH, 'rb') as f:
    data = pickle.load(f)
    model = data['model']
    scaler = data['scaler']

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_text = ""
    if request.method == 'POST':
        # Retrieve form data
        pclass = int(request.form['pclass'])
        sex = 1 if request.form['sex'] == 'male' else 0
        age = float(request.form['age'])
        sibsp = int(request.form['sibsp'])
        fare = float(request.form['fare'])

        # Prepare features for prediction
        features = np.array([[pclass, sex, age, sibsp, fare]])
        features_scaled = scaler.transform(features)
        
        # Predict
        prediction = model.predict(features_scaled)[0]
        prediction_text = "Survived" if prediction == 1 else "Did Not Survive"

    return render_template('index.html', result=prediction_text)

if __name__ == '__main__':
    app.run(debug=True)