# --- IMPORT BLOCK ---
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Sklearn for preprocessing and modeling
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Configure plot style
sns.set_theme(style="whitegrid")
import warnings
warnings.filterwarnings('ignore')
#data procecing


#////////////////////////////////////////////////
# 1. Load Data
df_titanic = sns.load_dataset('titanic')

# 2. Data Cleaning
# Drop irrelevant columns (deck has too many missing, others are redundant)
cols_to_drop = ['deck', 'embark_town', 'alive', 'who', 'adult_male', 'class']
df_titanic.drop(columns=cols_to_drop, inplace=True)

# Fill missing values
df_titanic['age'] = df_titanic['age'].fillna(df_titanic['age'].median())
df_titanic['embarked'] = df_titanic['embarked'].fillna(df_titanic['embarked'].mode()[0])
df_titanic.dropna(subset=['embarked'], inplace=True) # Ensure clean

# 3. Feature Engineering
# FamilySize
df_titanic['FamilySize'] = df_titanic['sibsp'] + df_titanic['parch'] + 1
# IsAlone
df_titanic['IsAlone'] = (df_titanic['FamilySize'] == 1).astype(int)

# 4. Categorical Encoding (One-Hot for nominal, Label for binary/ordinal)
# Using get_dummies for Sex and Embarked
df_titanic = pd.get_dummies(df_titanic, columns=['sex', 'embarked'], drop_first=True)

# 5. Outlier Handling (Simple clipping for Fare to reduce skewness)
# Using IQR to cap Fare
Q1 = df_titanic['fare'].quantile(0.25)
Q3 = df_titanic['fare'].quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR
df_titanic['fare'] = np.where(df_titanic['fare'] > upper_bound, upper_bound, df_titanic['fare'])

# 6. Scaling
scaler_t = StandardScaler()
num_cols = ['age', 'fare', 'FamilySize']
df_titanic[num_cols] = scaler_t.fit_transform(df_titanic[num_cols])

# Define features (X) and target (y)
X = df_titanic.drop(columns=['survived'])
y = df_titanic['survived']

# 7. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Titanic Preprocessed Shape:", X_train.shape)#
#//////////////////////////////////////////////////////////////:
#modeling

# 1. Logistic Regression
log_reg = LogisticRegression(max_iter=500, random_state=42)
log_reg.fit(X_train, y_train)

# 2. K-Nearest Neighbors
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

print("Models Trained Successfully.")
#//////////////////////////////////////////////////////////////////////
# evaluation and ploting
# --- PROJECT 02: EVALUATION & PLOT BLOCK ---

models = {'Logistic Regression': log_reg, 'KNN': knn}
plt.figure(figsize=(12, 5))

for i, (name, model) in enumerate(models.items()):
    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    print(f"--- {name} ---")
    print(f"Accuracy: {acc:.4f}")
    print("Classification Report:\n", classification_report(y_test, y_pred))

    # Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    plt.subplot(1, 2, i + 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'{name} Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')

plt.tight_layout()
plt.show()