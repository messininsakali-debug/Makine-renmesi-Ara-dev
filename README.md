# Makine-orenmesi-Ara-odev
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
