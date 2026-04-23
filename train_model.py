import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load Dataset
url = "https://raw.githubusercontent.com/vega/vega-datasets/master/data/seattle-weather.csv"
df = pd.read_csv(url)

# Data Preprocessing
df['rain'] = df['weather'].apply(lambda x: 1 if x in ['rain', 'drizzle'] else 0)
features = ['precipitation', 'temp_max', 'temp_min', 'wind']
X = df[features]
y = df['rain']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))

# Save the model
model_filename = 'rf_rain_model.pkl'
joblib.dump(rf_model, model_filename)
print(f"Model saved as {model_filename}")
