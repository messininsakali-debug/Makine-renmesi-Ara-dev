"""


Ödev Soruları
Python dosyanızın başına docstring ekleyin. Docstring içinde ödevin amacını, kullanılan kütüphaneleri ve çalıştırma adımlarını kısaca açıklayın.
Veri setini pandas DataFrame olarak hazırlayın veya CSV dosyasından okuyun.
Veri setinin ilk satırlarını, satır-sütun sayısını ve hedef değişken dağılımını inceleyin.
Eksik değer kontrolü yapın. Eksik değer varsa uygun şekilde doldurun veya temizleyin.
Kategorik değişkenleri One-Hot Encoding veya uygun bir yöntemle sayısal forma dönüştürün.
Sayısal değişkenlerde gerekli gördüğünüz yerlerde ölçekleme uygulayın.
En az 1 tane basit öznitelik üretin. Örnek: gelir_grubu, destek_talebi_var_mi, abonelik_yili veya benzer anlamlı bir değişken.
Veriyi train, validation ve test kümelerine ayırın. Sınıflandırma problemi olduğu için mümkünse stratify kullanın.
En az 2 model eğitin. Önerilen modeller: Logistic Regression ve KNN. İsterseniz Decision Tree modelini bonus olarak ekleyebilirsiniz.
Validation sonuçlarına göre modelleri karşılaştırın ve seçtiğiniz modeli test verisi üzerinde değerlendirin.
Test seti için confusion matrix, accuracy, precision, recall ve F1-score değerlerini yazdırın.
Kodun sonunda kısa bir yorum çıktısı üretin: Hangi model daha iyi oldu? Sizce neden?
Beklenen Çıktılar
Temel veri inceleme çıktıları
Ön işleme adımları uygulanmış veri akışı
En az iki modelin validation performans karşılaştırması
Seçilen modelin test performansı ve kısa yorum


"""

"""
Amaç:
    Sentetik müşteri verisi üzerinde müşteri ayrılma (churn) tahmini yapmak;
    eksik değer işleme, One-Hot Encoding, ölçekleme ve basit öznitelik üretimi
    uyguladıktan sonra Logistic Regression, KNN ve Decision Tree modellerini
    validation kümesinde karşılaştırıp en iyi modeli test kümesinde değerlendirmek.

Kullanılan Kütüphaneler:
    - numpy
    - pandas
    - scikit-learn (train_test_split, ColumnTransformer, Pipeline, SimpleImputer,
      OneHotEncoder, StandardScaler, LogisticRegression, KNeighborsClassifier,
      DecisionTreeClassifier, metrikler)

Çalıştırma Adımları:
    1. pip install numpy pandas scikit-learn
    2. python odev_musteri_churn.py
"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 2. Veri setini pandas DataFrame olarak hazırlama (300 satırlık sentetik müşteri verisi)
rng = np.random.default_rng(42)
n_samples = 300

yas = rng.integers(18, 66, size=n_samples)
gelir = rng.normal(loc=45000, scale=15000, size=n_samples).clip(15000, 120000).round(0)
abonelik_suresi = rng.integers(1, 61, size=n_samples)  # ay cinsinden
destek_talebi_sayisi = rng.poisson(lam=2.2, size=n_samples).clip(0, 10)
sehir = rng.choice(["İstanbul", "Ankara", "İzmir", "Bursa"], size=n_samples, p=[0.40, 0.25, 0.20, 0.15])
uyelik_tipi = rng.choice(["Temel", "Standart", "Premium"], size=n_samples, p=[0.45, 0.35, 0.20])

# Gerçekçi bir churn olasılığı üretimi (destek talebi artınca ve abonelik kısalınca risk artar)
logit = (
    -0.8
    + 0.45 * destek_talebi_sayisi
    - 0.04 * abonelik_suresi
    - 0.000018 * (gelir - 45000)
    + np.where(uyelik_tipi == "Temel", 0.55, np.where(uyelik_tipi == "Premium", -0.60, 0.0))
    + np.where(sehir == "İstanbul", 0.15, 0.0)
)
churn_prob = 1 / (1 + np.exp(-logit))
churn = rng.binomial(1, churn_prob)

df = pd.DataFrame({
    "yas": yas,
    "gelir": gelir,
    "abonelik_suresi": abonelik_suresi,
    "destek_talebi_sayisi": destek_talebi_sayisi,
    "sehir": sehir,
    "uyelik_tipi": uyelik_tipi,
    "churn": churn,
})

# Eksik değer kontrolünü anlamlı göstermek için birkaç rastgele eksik değer ekleyelim
missing_idx_gelir = rng.choice(df.index, size=6, replace=False)
missing_idx_sehir = rng.choice(df.index, size=4, replace=False)
df.loc[missing_idx_gelir, "gelir"] = np.nan
df.loc[missing_idx_sehir, "sehir"] = np.nan

# 3. İlk satırlar, satır-sütun sayısı ve hedef değişken dağılımı
print("İlk 5 satır:")
print(df.head())
print("\nSatır ve sütun sayısı:", df.shape)
print("\nHedef değişken (churn) dağılımı:")
print(df["churn"].value_counts())
print("\nHedef değişken (churn) oranları:")
print(df["churn"].value_counts(normalize=True).round(4))

# 4. Eksik değer kontrolü
print("\nEksik değer sayıları:")
print(df.isna().sum())

# 7. En az 1 basit öznitelik üretimi
df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
df["abonelik_yili"] = (df["abonelik_suresi"] / 12).round(2)

# Özellik ve hedef ayrımı
X = df.drop(columns=["churn"])
y = df["churn"]

numeric_cols = ["yas", "gelir", "abonelik_suresi", "destek_talebi_sayisi", "abonelik_yili"]
categorical_cols = ["sehir", "uyelik_tipi", "destek_talebi_var_mi"]

# 8. Stratified Train / Validation / Test ayrımı (%60 / %20 / %20)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
)
print(f"\nVeri bölümleme -> Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")

# 4, 5, 6. Eksik değer doldurma + One-Hot Encoding + Sayısal ölçekleme
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, categorical_cols),
])

# 9. En az 2 model eğitimi (Logistic Regression, KNN ve bonus Decision Tree)
models = {
    "LogisticRegression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=11),
    "DecisionTree": DecisionTreeClassifier(max_depth=4, random_state=42),
}

val_results = []
trained_pipelines = {}

for name, clf in models.items():
    pipe = Pipeline(steps=[
        ("prep", preprocessor),
        ("model", clf),
    ])
    pipe.fit(X_train, y_train)
    trained_pipelines[name] = pipe

    y_val_pred = pipe.predict(X_val)
    val_results.append({
        "Model": name,
        "Val_Accuracy": round(accuracy_score(y_val, y_val_pred), 4),
        "Val_Precision": round(precision_score(y_val, y_val_pred, zero_division=0), 4),
        "Val_Recall": round(recall_score(y_val, y_val_pred, zero_division=0), 4),
        "Val_F1": round(f1_score(y_val, y_val_pred, zero_division=0), 4),
    })

val_df = pd.DataFrame(val_results).sort_values(by="Val_F1", ascending=False)
print("\nValidation Performans Karşılaştırması:")
print(val_df.to_string(index=False))

# 10. Validation sonucuna göre model seçimi ve test verisi üzerinde değerlendirme
best_model_name = val_df.iloc[0]["Model"]
best_pipe = trained_pipelines[best_model_name]

# Final değerlendirme öncesi train + val birleştirilip seçilen model yeniden eğitilir
X_train_val = pd.concat([X_train, X_val], axis=0)
y_train_val = pd.concat([y_train, y_val], axis=0)
best_pipe.fit(X_train_val, y_train_val)

y_test_pred = best_pipe.predict(X_test)

# 11. Test seti için confusion matrix, accuracy, precision, recall ve F1-score
cm = confusion_matrix(y_test, y_test_pred)
test_acc = accuracy_score(y_test, y_test_pred)
test_prec = precision_score(y_test, y_test_pred, zero_division=0)
test_rec = recall_score(y_test, y_test_pred, zero_division=0)
test_f1 = f1_score(y_test, y_test_pred, zero_division=0)

print(f"\nSeçilen En İyi Model: {best_model_name}")
print("Test Confusion Matrix:")
print(cm)
print(f"Test Accuracy : {test_acc:.4f}")
print(f"Test Precision: {test_prec:.4f}")
print(f"Test Recall   : {test_rec:.4f}")
print(f"Test F1-Score : {test_f1:.4f}")

# 12. Kısa yorum çıktısı
print("\nYorum:")
print(
    f"Validation F1 skoruna göre en iyi model {best_model_name} olmuştur. "
    "Churn olasılığı abonelik süresi, destek talebi sayısı, gelir ve üyelik tipi "
    "gibi değişkenlerle düzenli bir ilişki gösterdiği için ölçeklenmiş sayısal ve "
    "One-Hot kodlanmış özellikler üzerinde daha dengeli genelleme performansı sunmuştur."
)