from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Charger le modèle
print("Chargement du modèle...")
model = joblib.load('house_price_model.pkl')
print("Modèle chargé avec succès !")

@app.route('/')
def home():
    """Page d'accueil avec le formulaire"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Prédiction du prix"""
    try:
        # Récupérer les données du formulaire
        size = float(request.form['size'])
        rooms = int(request.form['rooms'])
        location = request.form['location']
        condition = request.form['condition']
        
        # Créer un DataFrame avec les données
        input_data = pd.DataFrame({
            'size': [size],
            'rooms': [rooms],
            'location': [location],
            'condition': [condition]
        })
        
        # Faire la prédiction
        prediction = model.predict(input_data)[0]
        
        # Formater le résultat
        price_formatted = f"${prediction:,.2f}"
        
        return render_template('index.html', 
                               prediction=price_formatted,
                               size=size,
                               rooms=rooms,
                               location=location,
                               condition=condition,
                               success=True)
    
    except Exception as e:
        return render_template('index.html', 
                               error=f"Erreur: {str(e)}",
                               success=False)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API REST pour prédiction (format JSON)"""
    try:
        data = request.get_json()
        
        size = float(data['size'])
        rooms = int(data['rooms'])
        location = data['location']
        condition = data['condition']
        
        input_data = pd.DataFrame({
            'size': [size],
            'rooms': [rooms],
            'location': [location],
            'condition': [condition]
        })
        
        prediction = model.predict(input_data)[0]
        
        return jsonify({
            'success': True,
            'prediction': f"${prediction:,.2f}",
            'prediction_raw': float(prediction)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    print("Démarrage du serveur Flask...")
    print("Ouvrez http://localhost:5000 dans votre navigateur")
    app.run(debug=True, port=5000)