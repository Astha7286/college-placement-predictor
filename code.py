import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("placement_data.csv")

# Features and target
X = data.drop("placed", axis=1)
y = data["placed"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# User Input for Prediction
print("\nEnter Student Details:")
cgpa = float(input("CGPA: "))
internships = int(input("Internships: "))
projects = int(input("Projects: "))
certifications = int(input("Certifications: "))
aptitude = float(input("Aptitude Score: "))

# Predict placement
result = model.predict([[cgpa, internships, projects, certifications, aptitude]])

if result[0] == 1:
    print(" Likely to be Placed")
else:
    print(" Not Likely to be Placed")
