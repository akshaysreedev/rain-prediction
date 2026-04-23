import json

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Ensemble Learning Techniques\n",
    "\n",
    "This notebook covers the theory and implementation of Ensemble Learning, specifically focusing on Random Forest for Rain Prediction."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Theory: What is Ensemble Learning?\n",
    "Ensemble learning is a machine learning paradigm where multiple models (often called \"weak learners\") are trained to solve the same problem and combined to get better results. The main hypothesis is that when weak models are correctly combined we can obtain more accurate and/or robust models.\n",
    "\n",
    "### Key Concepts:\n",
    "- **Bagging (Bootstrap Aggregating):** Trains multiple models in parallel on random subsets of the data (with replacement). Example: Random Forest.\n",
    "- **Boosting:** Trains models sequentially, where each new model focuses on correcting the errors made by the previous ones. Example: AdaBoost, Gradient Boosting.\n",
    "- **Stacking:** Trains several different base models and uses another machine learning model (meta-learner) to output the final prediction based on the base models' predictions."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.ensemble import RandomForestClassifier\n",
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.tree import DecisionTreeClassifier\n",
    "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix\n",
    "import joblib\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Load Dataset\n",
    "# We use the Seattle Weather dataset for Rain Prediction\n",
    "url = \"https://raw.githubusercontent.com/vega/vega-datasets/master/data/seattle-weather.csv\"\n",
    "df = pd.read_csv(url)\n",
    "print(df.head())\n",
    "print(\"\\nDataset Info:\")\n",
    "df.info()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Data Preprocessing\n",
    "# Target variable: 'weather' -> create binary 'rain' (1 if rain/drizzle, else 0)\n",
    "df['rain'] = df['weather'].apply(lambda x: 1 if x in ['rain', 'drizzle'] else 0)\n",
    "\n",
    "# Select features and target\n",
    "features = ['precipitation', 'temp_max', 'temp_min', 'wind']\n",
    "X = df[features]\n",
    "y = df['rain']\n",
    "\n",
    "# Check for missing values\n",
    "print(\"Missing values:\\n\", X.isnull().sum())\n",
    "\n",
    "# Split data\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
    "print(f\"\\nTraining samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Model Implementation and Training\n",
    "# 1. Random Forest Classifier\n",
    "rf_model = RandomForestClassifier(n_estimators=100, random_state=42)\n",
    "rf_model.fit(X_train, y_train)\n",
    "rf_pred = rf_model.predict(X_test)\n",
    "\n",
    "# 2. Logistic Regression\n",
    "lr_model = LogisticRegression(random_state=42)\n",
    "lr_model.fit(X_train, y_train)\n",
    "lr_pred = lr_model.predict(X_test)\n",
    "\n",
    "# 3. Decision Tree\n",
    "dt_model = DecisionTreeClassifier(random_state=42)\n",
    "dt_model.fit(X_train, y_train)\n",
    "dt_pred = dt_model.predict(X_test)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Evaluation and Comparison\n",
    "def evaluate_model(name, y_true, y_pred):\n",
    "    acc = accuracy_score(y_true, y_pred)\n",
    "    print(f\"--- {name} ---\")\n",
    "    print(f\"Accuracy: {acc:.4f}\")\n",
    "    print(\"Classification Report:\\n\", classification_report(y_true, y_pred))\n",
    "\n",
    "evaluate_model(\"Random Forest\", y_test, rf_pred)\n",
    "evaluate_model(\"Logistic Regression\", y_test, lr_pred)\n",
    "evaluate_model(\"Decision Tree\", y_test, dt_pred)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Save the trained Random Forest model\n",
    "model_filename = 'rf_rain_model.pkl'\n",
    "joblib.dump(rf_model, model_filename)\n",
    "print(f\"Model saved successfully as {model_filename}\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open("c:/Users/saiba/OneDrive/Documents/project.py/Ensemble_Learning_Techniques.ipynb", "w") as f:
    json.dump(notebook, f, indent=1)
