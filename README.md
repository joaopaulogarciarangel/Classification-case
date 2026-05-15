# Binary Classification — Spaceship Titanic (Kaggle)

> Predicting which passengers were transported to an alternate dimension: conditional probabilistic imputation + 4 boosting models optimized via RandomizedSearchCV — best Kaggle accuracy **79.93%** (LightGBM).

*Leia em [Português](README.pt-BR.md)*

## Summary

- **Problem:** Kaggle binary classification — predict whether each passenger aboard the Spaceship Titanic was transported to an alternate dimension during a space-time anomaly collision.
- **Approach:** Systematic missing-value imputation using conditional probabilities (P(Destination|HomePlanet), P(Destination|CabinDeck)); feature engineering on cabin, spending, age, and family variables; 4 boosting models with RandomizedSearchCV (50 iterations, 5-fold CV).
- **Result:** LightGBM optimized → **79.93% accuracy** on Kaggle; best CV ROC-AUC 0.8821 (CatBoost optimized).
- **Skills demonstrated:** probabilistic imputation, feature engineering from composite variables, hyperparameter tuning, comparative evaluation across 4 gradient boosting algorithms.

**Stack:** Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · CatBoost · Matplotlib · Seaborn  
**Result:** Kaggle accuracy **79.93%** (LightGBM optimized)

## Problem

The [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) Kaggle competition poses a binary classification task: during a collision with a space-time anomaly, roughly half the passengers were transported to an alternate dimension. Given passenger records — cabin, home planet, destination, age, spending on ship amenities, and VIP status — the goal is to predict whether each person was transported (`Transported = True/False`).

## Approach

- **Exploratory data analysis:** distribution and transport rate examined per feature — CryoSleep and cabin decks B/C emerged as the strongest signals.
- **Conditional probabilistic imputation:** missing values in `Destination` filled using computed conditional probabilities P(Destination|HomePlanet) and P(Destination|CabinDeck), combining both signals in a two-pass fallback (HomePlanet first, CabinDeck second).
- **Spending feature engineering:** zero/low/medium/high bins for RoomService, FoodCourt, ShoppingMall, Spa, and VRDeck — non-linear transport rates motivated the discretization.
- **Additional features:** CabinDeckNum (deck split into 5-unit ranges), age groups, Family flag (passengers sharing a last name within the same group ID).
- **4 models evaluated:** Random Forest · XGBoost · LightGBM · CatBoost — initial submissions followed by hyperparameter optimization via RandomizedSearchCV.

## Results & findings

- **CryoSleep** is the strongest predictor: passengers in suspension showed substantially higher transport rates.
- **Cabin decks B and C** had markedly higher transport rates than all other decks.
- **Children** (youngest age group) had much higher transport rates than adults.
- **Spending amounts** are strong non-linear signals: high ShoppingMall and FoodCourt spending correlated with higher transport rates — opposite of Spa and VRDeck.
- Hyperparameter tuning reduced overfitting across all models: Random Forest delta ROC-AUC ~0.12 → ~0.05; XGBoost ~0.08 → ~0.02; LightGBM ~0.07 → ~0.02.

| Model | Kaggle Accuracy | Best CV ROC-AUC |
|-------|----------------|-----------------|
| Random Forest (Optimized) | 0.7942 | 0.8777 |
| XGBoost (Optimized) | 0.7989 | 0.8813 |
| LightGBM (Optimized) | **0.7993** | 0.8814 |
| CatBoost (Optimized) | 0.7989 | **0.8821** |

## Dataset

**Spaceship Titanic** · [kaggle.com/competitions/spaceship-titanic](https://www.kaggle.com/competitions/spaceship-titanic)  
Binary classification competition · passenger records with 13 raw features covering cabin, home planet, destination, age, spending, and VIP status.

## Notebook

Full analysis — EDA, probabilistic imputation, feature engineering, modeling, and optimization — with all charts and step-by-step walkthrough in `notebook.ipynb`.
