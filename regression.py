import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib

np.random.seed(42)
n = 1000

size = np.random.normal(1500, 300, n)
rooms = np.random.randint(2, 6, n)

location = np.random.choice(['urban', 'suburban', 'rural'], n)
condition = np.random.choice(['new', 'good', 'old'], n)

# Create base price formula
price = (
    50000 +
    size * 120 +
    rooms * 10000 +
    np.where(location == 'urban', 30000, 0) +
    np.where(location == 'suburban', 15000, 0) +
    np.where(condition == 'new', 20000, 0) +
    np.where(condition == 'good', 10000, 0) +
    np.random.normal(0, 20000, n)
)

df = pd.DataFrame({
    'size': size,
    'rooms': rooms,
    'location': location,
    'condition': condition,
    'price': price
})

df.to_csv("synthetic_housing.csv", index=False)
df.head()
# Charger le Dataset
df = pd.read_csv("synthetic_housing.csv")
print(df.shape)  # Vérifier les dimensions
print(df.info())  # Voir les types de données

# Séparer les Features et la Target (X, y)
X = df.drop('price', axis=1)  # Toutes les colonnes sauf 'price'
y = df['price']  # Uniquement la colonne 'price'

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
# Identifier les Colonnes Numériques et Catégorielles
# Colonnes numériques
numerical_cols = ['size', 'rooms']

# Colonnes catégorielles
categorical_cols = ['location', 'condition']

print(f"Colonnes numériques: {numerical_cols}")
print(f"Colonnes catégorielles: {categorical_cols}")
# Préprocessing (Encoding + Scaling)

# Créer le préprocesseur pour les données numériques
numerical_transformer = StandardScaler()

# Créer le préprocesseur pour les données catégorielles
categorical_transformer = OneHotEncoder(drop='first', handle_unknown='ignore')

# Combiner les deux avec ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ]
)
# Split Data (Diviser les données)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 20% pour le test, 80% pour l'entraînement
    random_state=42,    # Pour la reproductibilité
    shuffle=True        # Mélanger les données
)

print(f"Train set: {X_train.shape}")
print(f"Test set: {X_test.shape}")
# Créer le Pipeline & Entraîner le Modèle
# Créer le pipeline complet
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# Entraîner le modèle
model_pipeline.fit(X_train, y_train)

print("Modèle entraîné avec succès !")
# Évaluer le Modèle
# Faire des prédictions
y_pred_train = model_pipeline.predict(X_train)
y_pred_test = model_pipeline.predict(X_test)

# Calculer les métriques
train_mse = mean_squared_error(y_train, y_pred_train)
test_mse = mean_squared_error(y_test, y_pred_test)

train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)

print("=" * 50)
print("RÉSULTATS SUR LE TRAIN SET:")
print(f"MSE: {train_mse:.2f}")
print(f"RMSE: {train_mse**0.5:.2f}")
print(f"R² Score: {train_r2:.4f}")
print()
print("RÉSULTATS SUR LE TEST SET:")
print(f"MSE: {test_mse:.2f}")
print(f"RMSE: {test_mse**0.5:.2f}")
print(f"R² Score: {test_r2:.4f}")
print("=" * 50)

# Interprétation du R²
if test_r2 > 0.8:
    print("Excellent modèle !")
elif test_r2 > 0.6:
    print("Bon modèle")
else:
    print("Modèle à améliorer")

# Model Deployment - Sauvegarder le Modèle
joblib.dump(model_pipeline, 'house_price_model.pkl')
print("Modèle sauvegardé dans 'house_price_model.pkl'")

# Charger le Modèle + Fonction de Prédiction
loaded_model = joblib.load('house_price_model.pkl')

# Créer une fonction de prédiction
def predict_house_price(size, rooms, location, condition):
    """
    Prédit le prix d'une maison
    
    Paramètres:
    - size: superficie en m²
    - rooms: nombre de pièces
    - location: 'urban', 'suburban' ou 'rural'
    - condition: 'new', 'good' ou 'old'
    
    Retourne:
    - Prix prédit
    """
    # Créer un DataFrame avec les données d'entrée
    input_data = pd.DataFrame({
        'size': [size],
        'rooms': [rooms],
        'location': [location],
        'condition': [condition]
    })
    
    # Faire la prédiction
    predicted_price = loaded_model.predict(input_data)[0]
    
    return predicted_price

# Tester la fonction
print("\n--- TEST DE PRÉDICTION ---")
test_price = predict_house_price(
    size=2000,
    rooms=5,
    location='suburban',
    condition='new'
)

print(f"Villa suburbaine neuve (2000m², 5 pièces): ${predict_house_price(2000, 5, 'suburban', 'new'):,.2f}")