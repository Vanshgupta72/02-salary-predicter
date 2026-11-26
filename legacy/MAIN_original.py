import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "Salary_dataset.csv"

# Load dataset using a path relative to this script.
df = pd.read_csv(DATA_PATH)


# Some Extracts from the dataset
# print(df.head())
# print(df.shape)
# print(df.info())
# print(df.describe())

# Basic inspection 

df = df.drop("Unnamed: 0",axis=1) # droping the useless column

X = df.drop("Salary",axis=1)
y = df["Salary"]

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test =  train_test_split(X,y,test_size=0.2,random_state=42)

# Graphical analysis


# (i) Data Distribution (kinhi do ke beech ka )

# plt.figure(figsize=(8,5))
# plt.scatter(X,y)
# plt.xlabel("Years of experiance")
# plt.ylabel("Salary")
# plt.title("Exp vs salary")
# plt.show()


# (ii)  Correlation

# plt.figure(figsize=(5,4))
# sns.heatmap(
#     df.corr(numeric_only=True),
#     annot=True,
#     cmap = "Blues"
# )
# plt.show()

# (iii) Data distribution (individual features ka)

df.hist(figsize=(8,4))
plt.show()

# Model training 

from sklearn.linear_model import LinearRegression 
model =  LinearRegression()
model.fit(X_train,y_train)

# Predictions

y_pred = model.predict(X_test)

comparision = pd.DataFrame({
           "Actual salary": y_test,
           "Predicted Salary": y_pred
})

# print(comparision)

from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

mae = mean_absolute_error(y_test,y_pred)
mse = mean_squared_error(y_test,y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test,y_pred)

# print("MAE :", mae)
# print("MSE :", mse)
# print("RMSE :", rmse)
# print("R² Score :", r2)

# Model visualization 

# plt.figure(figsize=(8,5))

# plt.scatter(X,y,color='blue',label = 'Actual data')
# plt.plot(X,model.predict(X),color='red',linewidth = 3, label = 'Regression line')
# plt.xlabel('Years of experiance')
# plt.ylabel('Salary')
# plt.title('Linear regression')
# plt.legend()
# plt.show()

# Model coefficients

# print(model.coef_) # Slope 
# print(model.intercept_) # Intercepts

# Manual prediction

# salary = 5*model.coef_[0] + model.intercept_
# print(salary)
# print(model.predict([[5]]))

# Hyperparameter tunning

from sklearn.model_selection import GridSearchCV,RandomizedSearchCV

params = {
    'fit_intercept': [True,False],
    'positive': [True,False]
}

grid = GridSearchCV(
    estimator= LinearRegression(),
    param_grid= params,
    scoring= "r2",
    cv=5
)

grid.fit(X_train,y_train)

results = pd.DataFrame(grid.cv_results_)

results[
    [
        "params",
        "mean_test_score",
        "rank_test_score"
    ]
]

# Model Saving

# import joblib

# joblib.dump(
#     model,
#     "models/salary_model.pkl"
# )

# # Load model 

# loaded_model = joblib.load(
#     "models/salary_model.pkl"
# )

# prediction = loaded_model.predict(
#     [[5]]
# )