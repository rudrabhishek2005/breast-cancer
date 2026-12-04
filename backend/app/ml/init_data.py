"""
Generate standard baseline datasets for HyperBench AI.
1. Titanic (Binary Classification)
2. California Housing (Regression)
3. Wine Recognition (Multiclass Classification)
"""
import os
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing, load_wine

os.makedirs("data", exist_ok=True)

# 1. California Housing (Regression)
housing = fetch_california_housing(as_frame=True)
df_housing = housing.frame.copy()
# Target is MedHouseVal
df_housing.to_csv("data/california_housing.csv", index=False)
print("Saved data/california_housing.csv:", df_housing.shape)

# 2. Wine (Multiclass Classification)
wine = load_wine(as_frame=True)
df_wine = wine.frame.copy()
# Rename target
df_wine.rename(columns={"target": "cultivar"}, inplace=True)
df_wine.to_csv("data/wine_quality.csv", index=False)
print("Saved data/wine_quality.csv:", df_wine.shape)

# 3. Titanic / Realistic Churn Binary Classification
# We can create a rich Titanic dataset with typical missing values and mixed types
np.random.seed(42)
n = 891
pclasses = np.random.choice([1, 2, 3], size=n, p=[0.24, 0.21, 0.55])
sexes = np.random.choice(["male", "female"], size=n, p=[0.65, 0.35])
ages = np.random.normal(loc=29.7, scale=14.5, size=n).round(1)
ages = np.where(ages < 0.5, 1.0, ages)
# Add realistic missing values (~20% missing age)
missing_age_idx = np.random.choice(n, size=int(0.198 * n), replace=False)
ages[missing_age_idx] = np.nan

sibsp = np.random.choice([0, 1, 2, 3, 4], size=n, p=[0.68, 0.23, 0.05, 0.02, 0.02])
parch = np.random.choice([0, 1, 2, 3], size=n, p=[0.76, 0.13, 0.09, 0.02])
fares = np.where(pclasses == 1, np.random.exponential(50) + 30,
        np.where(pclasses == 2, np.random.exponential(15) + 10,
                               np.random.exponential(8) + 7)).round(2)
embarked = np.random.choice(["S", "C", "Q"], size=n, p=[0.72, 0.19, 0.09])

# Calculate realistic survival probability
logits = (
    -0.8
    + (1.8 * (sexes == "female"))
    - (0.7 * (pclasses == 3))
    + (0.6 * (pclasses == 1))
    - (0.02 * np.nan_to_num(ages, nan=29.7))
    + (0.005 * fares)
    - (0.25 * (sibsp + parch))
)
probs = 1 / (1 + np.exp(-logits))
survived = (np.random.rand(n) < probs).astype(int)

df_titanic = pd.DataFrame({
    "PassengerId": range(1, n + 1),
    "Survived": survived,
    "Pclass": pclasses,
    "Sex": sexes,
    "Age": ages,
    "SibSp": sibsp,
    "Parch": parch,
    "Fare": fares,
    "Embarked": embarked
})
df_titanic.to_csv("data/titanic.csv", index=False)
print("Saved data/titanic.csv:", df_titanic.shape, "Survived balance:", df_titanic["Survived"].value_counts(normalize=True).to_dict())
