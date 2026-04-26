from flask import Flask, render_template, request
import numpy as np
import pickle
import os

# load model (correct path)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'model', 'model.pkl')

model = pickle.load(open(model_path, 'rb'))

# flask app
app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # get input
        features = request.form['features']

        # convert string -> list
        features_list = [float(x) for x in features.split(',')]

        # check length
        if len(features_list) != 30:
            return render_template('index.html', message=["❌ Please enter exactly 30 values"])

        # reshape for model
        np_features = np.array(features_list).reshape(1, -1)

        # prediction
        prediction = model.predict(np_features)

        if prediction[0] == 1:
            result = "Not Cancrouse"
        else:
            result = "Cancrouse"

        return render_template('index.html', message=[result])

    except Exception as e:
        return render_template('index.html', message=[f"Error: {str(e)}"])


if __name__ == "__main__":
    app.run(debug=True)