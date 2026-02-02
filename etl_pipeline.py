import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# EXTRACT
data = pd.read_csv("titanic.csv")

# TRANSFORM
data = data[['Survived', 'Pclass', 'Sex', 'Age', 'Fare']]
data['Age'] = data['Age'].fillna(data['Age'].mean())
data['Sex'] = data['Sex'].map({'male': 0, 'female': 1})

# LOAD
conn = sqlite3.connect("titanic.db")
data.to_sql("passengers", conn, if_exists="replace", index=False)

# VISUALIZE
data['Age'].hist()
plt.title("Age Distribution")
plt.savefig("age_distribution.png")

# ML MODEL
X = data[['Pclass', 'Sex', 'Age', 'Fare']]
y = data['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LogisticRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, pred))

conn.close()
