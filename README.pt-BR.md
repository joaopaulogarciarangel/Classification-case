# Classificação Binária — Spaceship Titanic (Kaggle)

> Prever quais passageiros foram transportados para uma dimensão alternativa: imputação probabilística condicional + 4 modelos de boosting otimizados com RandomizedSearchCV — melhor acurácia no Kaggle **79,93%** (LightGBM).

*Read in [English](README.md)*

## Resumo

- **Problema:** classificação binária no Kaggle — prever se cada passageiro da Spaceship Titanic foi transportado para uma dimensão alternativa durante uma colisão com uma anomalia espaço-temporal.
- **Abordagem:** imputação sistemática de valores nulos com probabilidades condicionais (P(Destination|HomePlanet), P(Destination|CabinDeck)); feature engineering em cabine, gastos, idade e família; 4 modelos de boosting com RandomizedSearchCV (50 iterações, 5-fold CV).
- **Resultado:** LightGBM otimizado → **79,93% de acurácia** no Kaggle; melhor ROC-AUC em CV: 0,8821 (CatBoost otimizado).
- **Skills:** imputação probabilística, feature engineering em variáveis compostas, tuning de hiperparâmetros, avaliação comparativa de 4 algoritmos de gradient boosting.

**Stack:** Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · CatBoost · Matplotlib · Seaborn  
**Resultado:** acurácia no Kaggle **79,93%** (LightGBM otimizado)

## Problema

A competição [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) do Kaggle propõe um problema de classificação binária: durante uma colisão com uma anomalia espaço-temporal, aproximadamente metade dos passageiros foi transportada para uma dimensão alternativa. A partir dos registros dos passageiros — cabine, planeta de origem, destino, idade, gastos nas comodidades da nave e status VIP — o objetivo é prever se cada pessoa foi transportada (`Transported = True/False`).

## Abordagem

- **Análise exploratória:** distribuição e taxa de transporte examinadas por feature — CryoSleep e decks B/C da cabine emergiram como os sinais mais fortes.
- **Imputação probabilística condicional:** valores nulos em `Destination` preenchidos com probabilidades condicionais calculadas P(Destination|HomePlanet) e P(Destination|CabinDeck), combinando os dois sinais em fallback de dois passos (HomePlanet primeiro, CabinDeck segundo).
- **Feature engineering de gastos:** bins zero/baixo/médio/alto para RoomService, FoodCourt, ShoppingMall, Spa e VRDeck — taxas de transporte não lineares motivaram a discretização.
- **Features adicionais:** CabinDeckNum (deck dividido em faixas de 5 unidades), grupos de idade, flag de família (passageiros com mesmo sobrenome no mesmo grupo).
- **4 modelos avaliados:** Random Forest · XGBoost · LightGBM · CatBoost — submissão inicial seguida de otimização de hiperparâmetros com RandomizedSearchCV.

## Resultados e achados

- **CryoSleep** é o preditor mais forte: passageiros em animação suspensa tiveram taxas de transporte substancialmente mais altas.
- **Decks B e C** da cabine apresentam taxas de transporte marcadamente mais altas que os demais decks.
- **Crianças** (grupo de idade mais jovem) tiveram taxas de transporte muito superiores às dos adultos.
- **Valores de gasto** são sinais não lineares fortes: ShoppingMall e FoodCourt altos correlacionam com maiores taxas de transporte — o oposto de Spa e VRDeck.
- A otimização de hiperparâmetros reduziu o overfitting em todos os modelos: Random Forest delta ROC-AUC ~0,12 → ~0,05; XGBoost ~0,08 → ~0,02; LightGBM ~0,07 → ~0,02.

| Modelo | Acurácia (Kaggle) | Melhor ROC-AUC (CV) |
|--------|------------------|----------------------|
| Random Forest (Otimizado) | 0,7942 | 0,8777 |
| XGBoost (Otimizado) | 0,7989 | 0,8813 |
| LightGBM (Otimizado) | **0,7993** | 0,8814 |
| CatBoost (Otimizado) | 0,7989 | **0,8821** |

## Dataset

**Spaceship Titanic** · [kaggle.com/competitions/spaceship-titanic](https://www.kaggle.com/competitions/spaceship-titanic)  
Competição de classificação binária · registros de passageiros com 13 features brutas cobrindo cabine, planeta de origem, destino, idade, gastos e status VIP.

## Notebook

Análise completa — EDA, imputação probabilística, feature engineering, modelagem e otimização —, com todos os gráficos e o passo a passo detalhado, em `notebook.ipynb` neste repositório.
