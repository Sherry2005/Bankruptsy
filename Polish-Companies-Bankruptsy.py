from scipy.io import arff
import pandas as pd
datasets={}
for i in range(1,6):
    file_path = fr'D:\polish+companies+bankruptcy+data\{i}year.arff'
    data, meta=arff.loadarff(file_path)
    df = pd.DataFrame(data)
    if 'class' in df.columns:
        df['class']=df['class'].str.decode('utf-8').astype(int)
    datasets[f'{i}year'] = df
df = pd.concat(datasets.values(), ignore_index=True)
print(datasets['1year'].head())
df.info()
df.describe()
df['class'].value_counts()
df=df.fillna(df.median())
from imblearn.over_sampling import SMOTE
X=df.drop('class', axis=1)
y=df['class']
sm=SMOTE()
X_resampled, y_resampled=sm.fit_resample(X, y)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline 
X_train, X_test, y_train, y_test= train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=1)
model= Pipeline([('scaler', StandardScaler()), ('logreg', LogisticRegression(max_iter=10000, solver='saga', class_weight='balanced'))])
model.fit(X_train, y_train)
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=42)
rf.fit(X_train, y_train)
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
y_pred_lr= model.predict(X_test)
y_prob_lr = model.predict_proba(X_test)[:,1]
print("\n===== LOGISTIC REGRESSION RESULTS =====")
print(classification_report(y_test, y_pred_lr))
print("ROC-AUC:", roc_auc_score(y_test, y_prob_lr))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))
y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]

print("\n===== RANDOM FOREST RESULTS =====")
print(classification_report(y_test, y_pred_rf))
print("ROC-AUC:", roc_auc_score(y_test, y_prob_rf))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))

import numpy as np
feature_importances= rf.feature_importances_
indices = np.argsort(feature_importances)[::-1]
print('\nTop 20 Most Important Features:')
for i in range(20):
    print(f"{i+1}. {X.columns[indices[i]]}: {feature_importances[indices[i]]:.4f}")

import matplotlib.pyplot as plt
plt.figure(figsize=(10,6))
plt.barh(X.columns[indices[:20]], feature_importances[indices[:20]])
plt.xlabel('Importance')
plt.title('Top 20 most Important Features')
plt.gca().invert_yaxis()
plt.show()

for name, df_year in datasets.items():
    Xy= df_year.fillna(df_year.median())
    X_test_year=Xy.drop('class', axis=1)
    y_test_year=Xy['class']

    y_pred=rf.predict(X_test_year)
    print(f'\n===== Results for {name} =====')
    print(classification_report(y_test_year, y_pred))

import joblib
joblib.dump(rf, "bankruptcy_rf_model.pkl")
joblib.dump(model, "bankruptcy_logreg_model.pkl")

rf = joblib.load("bankruptcy_rf_model.pkl")
