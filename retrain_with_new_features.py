# Retrain model with new features from survey.csv and update aftermath.csv
import numpy as np 
import pandas as pd 
from sklearn import preprocessing
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
import pickle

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

# Create lists by data type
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

# Gender normalization - Vectorized (Pandas 2.x compatible, no inplace=True)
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

# Encoding data
labelDict = {}
for feature in df:
    le = preprocessing.LabelEncoder()
    le.fit(df[feature])
    le_name_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    df[feature] = le.transform(df[feature])
    # Get labels
    labelKey = 'label_' + feature
    labelValue = [*le_name_mapping]
    labelDict[labelKey] = labelValue

# Drop 'Country' (if present in survey export)
df = df.drop(['Country'], axis=1, errors='ignore')

print(df.isnull().sum())  ## NO NULL values

# Scaling Age
scaler = MinMaxScaler()
df['Age'] = scaler.fit_transform(df[['Age']])

# Save the processed dataframe
df.to_csv('aftermath.csv', index=True)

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

# Train/test split (no leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model (train ONLY on training data)
classifier = RandomForestClassifier(n_estimators=100, criterion="entropy", random_state=42)
classifier.fit(X_train, y_train)

# Evaluate ONLY on unseen test data
y_pred = classifier.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, digits=4)

print("\n=== Hold-out test set evaluation (no leakage) ===")
print(f"Accuracy: {acc:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(report)

# 5-fold cross-validation (mean accuracy)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(classifier, X, y, cv=cv, scoring="accuracy")
print("\n=== 5-fold Cross-Validation ===")
print(f"Mean Accuracy: {cv_scores.mean():.4f}")

# Save the trained model
pickle.dump(classifier, open('model.pkl','wb'))

print(f"\nModel retrained and saved to 'model.pkl'")
print(f"Updated 'aftermath.csv' with {len(df)} rows and {len(df.columns)} columns")
print(f"New features added: interest_loss, persistent_sadness, panic_attacks, self_harm_thoughts, appetite_change, blood_sugar_level, blood_pressure_level")
