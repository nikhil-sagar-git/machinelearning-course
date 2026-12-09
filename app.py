from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

# Load model
model = pickle.load(open("cricket_model.pkl","rb"))

@app.route('/predict', methods=['POST'])
def predict():

    data = request.json

    overs = float(data['overs'])
    wickets = float(data['wickets'])
    runrate = float(data['runrate'])
    opponent = float(data['opponent'])

    balanced = int(data['balanced'])
    batting = int(data['batting'])
    bowling = int(data['bowling'])

    away = int(data['away'])
    home = int(data['home'])

    cloudy = int(data['cloudy'])
    overcast = int(data['overcast'])
    sunny = int(data['sunny'])

    features = np.array([[overs,wickets,runrate,opponent,
                          balanced,batting,bowling,
                          away,home,
                          cloudy,overcast,sunny]])

    prediction = model.predict(features)

    return jsonify({
        "score": round(prediction[0],2)
    })

if __name__ == "__main__":
    app.run(debug=True)