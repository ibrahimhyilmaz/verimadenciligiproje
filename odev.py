# =====================================================
# DIYABET TAHMINI - VERI MADENCILIGI PROJESI
# Egitim Verisi Miktarina Gore Model Basarimi ve Sure
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# -----------------------------------------------------
# 1. VERI SETINI OKUMA
# -----------------------------------------------------

df = pd.read_csv("diabetes.csv")

print("Veri seti boyutu:", df.shape)
print("\nIlk 5 kayit:")
print(df.head())

# Giris ve hedef degiskenlerini ayirma

X = df.drop("Outcome", axis=1)
y = df["Outcome"]


# -----------------------------------------------------
# 2. VERI ON ISLEME
# -----------------------------------------------------

# Bazi saglik olcumlerinde 0 degeri eksik veri
# anlamina gelebilir.

sifir_eksik_olanlar = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

X = X.copy()

for sutun in sifir_eksik_olanlar:
    X[sutun] = X[sutun].replace(0, np.nan)


# -----------------------------------------------------
# 3. EGITIM VE TEST VERISINI AYIRMA
# -----------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nEgitim verisi:", len(X_train))
print("Test verisi:", len(X_test))


# -----------------------------------------------------
# 4. SINIFLANDIRMA MODELLERINI TANIMLAMA
# -----------------------------------------------------

models = {

    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "KNN": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5))
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC(probability=True, random_state=42))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

}


# -----------------------------------------------------
# 5. DENEY AYARLARI
# -----------------------------------------------------

veri_oranlari = [10, 25, 50, 75, 100]

tekrar_sayisi = 10

sonuclar = []


# -----------------------------------------------------
# 6. MODELLERI EGITME VE TEST ETME
# -----------------------------------------------------

for oran in veri_oranlari:

    kisi_sayisi = int(len(X_train) * oran / 100 + 0.5)

    print(f"\n========== %{oran} EGITIM VERISI ==========")

    for tekrar in range(tekrar_sayisi):

        # Kullanilacak egitim verisini secme

        if oran == 100:

            X_alt = X_train.copy()
            y_alt = y_train.copy()

        else:

            X_alt, _, y_alt, _ = train_test_split(
                X_train,
                y_train,
                train_size=kisi_sayisi,
                stratify=y_train,
                random_state=100 + tekrar
            )

        # Her algoritma ayni egitim orneklerini kullanacak

        for model_adi, model in models.items():

            # Egitim suresini olcme

            baslangic = time.perf_counter()

            model.fit(X_alt, y_alt)

            bitis = time.perf_counter()

            egitim_suresi = bitis - baslangic

            # Test tahminleri

            tahmin = model.predict(X_test)

            tahmin_olasiliklari = model.predict_proba(X_test)[:, 1]

            # Performans metrikleri

            accuracy = accuracy_score(y_test, tahmin)

            precision = precision_score(
                y_test, tahmin, zero_division=0
            )

            recall = recall_score(
                y_test, tahmin, zero_division=0
            )

            f1 = f1_score(
                y_test, tahmin, zero_division=0
            )

            roc = roc_auc_score(
                y_test, tahmin_olasiliklari
            )

            # Sonuclari kaydetme

            sonuclar.append({

                "Model": model_adi,
                "Veri_Orani": oran,
                "Tekrar": tekrar + 1,
                "Kisi_Sayisi": len(X_alt),
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1_Score": f1,
                "ROC_AUC": roc,
                "Egitim_Suresi": egitim_suresi

            })

            print(
                f"{model_adi} | "
                f"Tekrar: {tekrar + 1} | "
                f"Accuracy: {accuracy:.4f} | "
                f"Sure: {egitim_suresi:.5f} sn"
            )


# -----------------------------------------------------
# 7. SONUCLARI DATAFRAME'E AKTARMA
# -----------------------------------------------------

sonuc_df = pd.DataFrame(sonuclar)

sonuc_df.to_csv(
    "deney_sonuclari.csv",
    index=False
)

print("\nTum deneyler tamamlandi!")

print("Toplam deney sayisi:", len(sonuc_df))


# -----------------------------------------------------
# 8. ORTALAMA SONUCLARI HESAPLAMA
# -----------------------------------------------------

ortalama_sonuclar = sonuc_df.groupby(
    ["Model", "Veri_Orani"]
).agg({

    "Accuracy": "mean",
    "Precision": "mean",
    "Recall": "mean",
    "F1_Score": "mean",
    "ROC_AUC": "mean",
    "Egitim_Suresi": "mean"

}).reset_index()


print("\n========== ORTALAMA SONUCLAR ==========")

print(ortalama_sonuclar.round(4).to_string(index=False))


ortalama_sonuclar.to_csv(
    "ortalama_sonuclar.csv",
    index=False
)


# -----------------------------------------------------
# 9. BASARIM GRAFIGI - ACCURACY
# -----------------------------------------------------

plt.figure(figsize=(9, 5))

for model_adi in models.keys():

    veriler = ortalama_sonuclar[
        ortalama_sonuclar["Model"] == model_adi
    ]

    plt.plot(
        veriler["Veri_Orani"],
        veriler["Accuracy"],
        marker="o",
        label=model_adi
    )

plt.title("Egitim Verisi Miktarina Gore Accuracy")
plt.xlabel("Egitim Verisi Orani (%)")
plt.ylabel("Accuracy")
plt.xticks(veri_oranlari)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("accuracy_grafigi.png", dpi=300)
plt.show()


# -----------------------------------------------------
# 10. BASARIM GRAFIGI - F1 SCORE
# -----------------------------------------------------

plt.figure(figsize=(9, 5))

for model_adi in models.keys():

    veriler = ortalama_sonuclar[
        ortalama_sonuclar["Model"] == model_adi
    ]

    plt.plot(
        veriler["Veri_Orani"],
        veriler["F1_Score"],
        marker="o",
        label=model_adi
    )

plt.title("Egitim Verisi Miktarina Gore F1 Score")
plt.xlabel("Egitim Verisi Orani (%)")
plt.ylabel("F1 Score")
plt.xticks(veri_oranlari)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("f1_grafigi.png", dpi=300)
plt.show()


# -----------------------------------------------------
# 11. EGITIM SURESI GRAFIGI
# -----------------------------------------------------

plt.figure(figsize=(9, 5))

for model_adi in models.keys():

    veriler = ortalama_sonuclar[
        ortalama_sonuclar["Model"] == model_adi
    ]

    plt.plot(
        veriler["Veri_Orani"],
        veriler["Egitim_Suresi"],
        marker="o",
        label=model_adi
    )

plt.title("Egitim Verisi Miktarina Gore Calisma Suresi")
plt.xlabel("Egitim Verisi Orani (%)")
plt.ylabel("Egitim Suresi (Saniye)")
plt.xticks(veri_oranlari)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("egitim_suresi_grafigi.png", dpi=300)
plt.show()


# -----------------------------------------------------
# 12. EN BASARILI MODELI BULMA
# -----------------------------------------------------

en_iyi_model = ortalama_sonuclar.loc[
    ortalama_sonuclar.groupby("Veri_Orani")["Accuracy"].idxmax()
]

print("\n========== HER ORAN ICIN EN BASARILI MODEL ==========")

print(
    en_iyi_model[
        ["Veri_Orani", "Model", "Accuracy", "F1_Score"]
    ].round(4).to_string(index=False)
)


print("\nPROJE TAMAMLANDI!")
