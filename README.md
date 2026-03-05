# House Price Prediction - Linear Regression
[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/Licence-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

##  Description
Projet de régression linéaire pour prédire le prix des maisons en fonction de :
- **Superficie** (size) en m²
- **Nombre de pièces** (rooms)
- **Localisation** (urban/suburban/rural)
- **État** (new/good/old)

## Technologies
- Python 3.12
- pandas
- numpy
- scikit-learn
- joblib
- matplotlib

## Structure du projet
linear-regression-housing/
├── regression.py # Code principal
├── synthetic_housing.csv # Données générées
├── requirements.txt #  Dépendances
├── README.md #  Documentation
├── .gitignore #  Fichiers ignorés
└── LICENSE #  Licence MIT 
>  `house_price_model.pkl` est généré à l'exécution.

---

##  Installation
```bash
# Cloner le repository
git clone https://github.com/dou/linear-regression-housing.git
cd linear-regression-housing
# Installer les dépendances
pip install -r requirements.txt
# Exécuter le script
python regression.py
```
Le script va :

-Générer les données synthétiques
-Entraîner le modèle de régression linéaire
-Évaluer les performances
-Sauvegarder le modèle
-Afficher des exemples de prédictions
##  Résultats Obtenus

### Métriques d'évaluation (Test Set)

| Métrique | Valeur | Interprétation |
|----------|--------|----------------|
| **R² Score** | **0.8267** | 82.67% de la variance expliquée |
| **RMSE** | **$18 991** | Erreur moyenne ~7.6% du prix |

### Interprétation

-  **R² > 0.8** →  Modèle **excellent**
- **Test R² > Train R²** → Pas d'overfitting, bonne généralisation

## Licence

Distribué sous la licence MIT. Voir le fichier [`LICENSE`](LICENSE) pour plus d'informations.
## Contact

| Information | Détail |
|-------------|--------|
| **Auteur** | KADIRI DOUA |
| **GitHub** | [github.com/dou](https://github.com/douaekad725-blip) |

<div align="center">

 Si ce projet t'a été utile, n'hésite pas à mettre une étoile !
Made  by DOUA KQDIRI 2026
</div>
```