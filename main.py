from sklearn.metrics import r2_score
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import joblib
import os

# Load dataset
data = pd.read_csv("data/weather.csv")

# Features and target
X = data[['day']]
y = data['temperature']

# Train model
model = LinearRegression()
model.fit(X, y)

# Prediction for future day
future_day = [[15]]
prediction = model.predict(future_day)
accuracy = r2_score(y, model.predict(X))
print("Model Accuracy:", round(accuracy * 100, 2), "%")


print("Predicted Temperature on Day 15:", round(prediction[0], 2))

# Create model folder if not exists
if not os.path.exists("model"):
    os.makedirs("model")

# Save trained model
joblib.dump(model, "model/weather_model.pkl")

# Plot results
plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("Day")
plt.ylabel("Temperature")
plt.title("Weather Prediction using Linear Regression")
plt.show()

print("Model saved successfully in model/weather_model.pkl")
