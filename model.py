# import libraries
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime, timezone

from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# models
from sklearn.ensemble import RandomForestClassifier

# Validation libraries
from sklearn import metrics
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_squared_error,
    precision_recall_curve,
)
from sklearn.model_selection import cross_val_score, StratifiedKFold


#Bagging
from sklearn.neighbors import KNeighborsClassifier

# Read the data
df = pd.read_csv('survey.csv')

# Drop columns (optional columns depend on survey export)
df = df.drop(['comments'], axis=1, errors='ignore')
df = df.drop(['state'], axis=1, errors='ignore')
df = df.drop(['Timestamp'], axis=1, errors='ignore')
df = df.drop(
    ['no_employees', 'self_employed', 'remote_work', 'tech_company', 'phys_health_consequence'],
    axis=1,
    errors='ignore',
)

# Five symptom columns (neutral = 3); add only if absent so survey.csv can define order/values
for col in (
    'interest_loss',
    'persistent_sadness',
    'panic_attacks',
    'self_harm_thoughts',
    'appetite_change',
):
    if col not in df.columns:
        df[col] = 3
    else:
        df[col] = df[col].fillna(3)

for col, lo, hi in (
    ('blood_sugar_level', 70, 180),
    ('blood_pressure_level', 90, 140),
):
    if col not in df.columns:
        rng = np.random.default_rng(42)
        df[col] = rng.integers(lo, hi + 1, size=len(df))
    else:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna((lo + hi) // 2).astype(int)

defaultInt = 0
defaultString = 'NaN'
defaultFloat = 0.0

# Create lists by data tpe
intFeatures = [
    'Age',
    'interest_loss',
    'persistent_sadness',
    'panic_attacks',
    'self_harm_thoughts',
    'appetite_change',
    'blood_sugar_level',
    'blood_pressure_level',
]
stringFeatures = ['Gender', 'Country', 'family_history', 'treatment', 'work_interfere',
                 'anonymity', 'leave', 'mental_health_consequence',
                 'coworkers', 'supervisor', 'mental_health_interview', 'phys_health_interview',
                 'mental_vs_physical', 'obs_consequence', 'benefits', 'care_options', 'wellness_program',
                 'seek_help']
floatFeatures = []

for feature in df:
    if feature in intFeatures:
        df[feature] = df[feature].fillna(defaultInt)
    elif feature in stringFeatures:
        df[feature] = df[feature].fillna(defaultString)
    elif feature in floatFeatures:
        df[feature] = df[feature].fillna(defaultFloat)
    else:
        print('Error: Feature %s not recognized.' % feature)

# Gender - Vectorized gender normalization (Pandas 2.x compatible, no inplace=True)
male_str = ["male", "m", "male-ish", "maile", "mal", "male (cis)", "make", "male ", "man", "msle", "mail", "malr", "cis man", "cis male"]
female_str = ["cis female", "f", "female", "woman", "femake", "cis-female/femme", "femail"]
trans_str = ["trans-female", "something kinda male?", "queer/she/they", "non-binary", "nah", "all", "enby", "fluid", "genderqueer", "androgyne", "agender", "male leaning androgynous", "guy (-ish) ^_^", "trans woman", "neuter", "female (trans)", "queer", "ostensibly male, unsure what that really means"]

# Convert Gender to lowercase and map to categories
df['Gender'] = df['Gender'].str.lower().map(
    lambda x: 'male' if x in male_str
    else 'female' if x in female_str
    else 'trans' if x in trans_str
    else x
)

# Remove rows with unwanted gender values
stk_list = ['a little about you', 'p']
df = df[~df['Gender'].isin(stk_list)]

# Handle Age column safely (Pandas 2.x compatible, no inplace=True)
df['Age'] = df['Age'].fillna(df['Age'].median())

# Clamp Age values to reasonable range
median_age = df['Age'].median()
df['Age'] = df['Age'].mask(df['Age'] < 18, median_age)
df['Age'] = df['Age'].mask(df['Age'] > 120, median_age)

df['age_range'] = pd.cut(df['Age'], [0,20,30,65,100], labels=["0-20", "21-30", "31-65", "66-100"], include_lowest=True)

df['work_interfere'] = df['work_interfere'].replace([defaultString], 'Don\'t know' )

#Encoding data
labelDict = {}
for feature in df:
    le = preprocessing.LabelEncoder()
    le.fit(df[feature])
    le_name_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    df[feature] = le.transform(df[feature])
    # Get labels
    labelKey = 'label_' + feature
    labelValue = [*le_name_mapping]
    labelDict[labelKey] =labelValue
    
for key, value in labelDict.items():print(key, value)

# Drop 'Country' (if present in survey export)
df = df.drop(['Country'], axis=1, errors='ignore')

print(df.isnull().sum())  ## NO NULL values

# Scaling Age
scaler = MinMaxScaler()
df['Age'] = scaler.fit_transform(df[['Age']])

# saving the dataframe
# df.to_csv('aftermath.csv')

feature_cols = [
    'Gender', 'family_history', 'work_interfere', 'anonymity', 'leave', 'mental_health_consequence',
    'interest_loss', 'persistent_sadness', 'panic_attacks', 'self_harm_thoughts', 'appetite_change',
    'coworkers', 'supervisor', 'mental_health_interview', 'phys_health_interview',
    'mental_vs_physical', 'obs_consequence', 'benefits', 'care_options', 'wellness_program',
    'seek_help',
    'blood_sugar_level', 'blood_pressure_level',
]
X = df[feature_cols]
y = df.treatment

# split X and y into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

methodDict = {}
rmseDict = ()

# feature importances 
# order -> Age, Gender, family_history, benefits, care_options, anonymity, leave, work_interfere

# Model 
classifier = RandomForestClassifier(
    n_estimators=100, criterion="entropy", random_state=42
)

# Train ONLY on training data
classifier.fit(X_train, y_train)

# Evaluate ONLY on unseen test data
y_pred = classifier.predict(X_test)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, digits=4)
report_dict = classification_report(y_test, y_pred, output_dict=True)

print("\n=== Hold-out test set evaluation (no leakage) ===")
print(f"Accuracy: {acc:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(report)

# 5-fold cross-validation (accuracy)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(classifier, X, y, cv=cv, scoring="accuracy")
print("\n=== 5-fold Cross-Validation ===")
print(f"Mean Accuracy: {cv_scores.mean():.4f}")

# Persist key metrics for the Flask UI (accuracy page).
# We use "weighted avg" from the classification report as an overall summary.
weighted = report_dict.get("weighted avg", {})
metrics_payload = {
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "holdout": {
        "accuracy": float(acc),
        "precision": float(weighted.get("precision", 0.0)),
        "recall": float(weighted.get("recall", 0.0)),
        "f1_score": float(weighted.get("f1-score", 0.0)),
    },
    "cross_validation": {
        "n_splits": 5,
        "mean_accuracy": float(cv_scores.mean()),
    },
}
with open("metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics_payload, f, indent=2)

#from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
# Generate predictions with the best method
#clf = AdaBoostClassifier()
#clf.fit(X, y)
#dfTestPredictions = clf.predict(X_test)
#accuracy = metrics.accuracy_score(y_test, dfTestPredictions)
#print("ACCURACY OF THE ADABOOST MODEL: ", accuracy*100)
#ACCURACY OF THE ADABOOST MODEL:  80.34603174603175

#knn = KNeighborsClassifier(n_neighbors=7)
#knn.fit(X_train, y_train)
#y_pred = knn.predict(X_test)
#print("ACCURACY OF THE KNN MODEL: ", metrics.accuracy_score(y_test, y_pred)) 
# ->  ACCURACY OF THE KNN MODEL:  0.7992063492063492

import pickle
pickle.dump(classifier, open('model.pkl','wb'))