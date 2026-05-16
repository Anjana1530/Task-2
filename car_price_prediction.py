import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("car data.csv")

# Convert categorical data to numbers
df["Fuel_Type"] = df["Fuel_Type"].map({"Petrol": 0, "Diesel": 1, "CNG": 2})
df["Selling_type"] = df["Selling_type"].map({"Dealer": 0, "Individual": 1})
df["Transmission"] = df["Transmission"].map({"Manual": 0, "Automatic": 1})

# Features and target
X = df[['Year', 'Present_Price', 'Driven_kms',
        'Fuel_Type', 'Selling_type',
        'Transmission', 'Owner']]

y = df['Selling_Price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("R2 Score:", r2_score(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))

# Sample prediction
sample = pd.DataFrame([[2020, 8.5, 20000, 0, 0, 0, 0]],
columns=X.columns)

predicted_price = model.predict(sample)

print("\nPredicted Car Price:", predicted_price[0])

# Graph
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Car Price Prediction")
plt.show()