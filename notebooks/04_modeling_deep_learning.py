# Entraînement, validation croisée et comparaison des modèles
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier


def main():
    racine = Path(__file__).resolve().parent.parent
    processed_dir = racine / "data" / "processed"
    models_dir = racine / "models"
    reports_dir = racine / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    X_train = sparse.load_npz(processed_dir / "X_train_processed.npz").toarray()
    X_test = sparse.load_npz(processed_dir / "X_test_processed.npz").toarray()
    y_train = pd.read_csv(processed_dir / "y_train.csv").squeeze().values
    y_test = pd.read_csv(processed_dir / "y_test.csv").squeeze().values

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    # Seuils de décision par modèle :
    # 0.50 pour les modèles entraînés avec class_weight="balanced",
    # 0.20 pour le MLP non pondéré (proche du taux de défaut ~19.61%).
    model_configs = {
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.08,
                max_depth=8,
                class_weight="balanced",
                random_state=42,
            ),
            0.50,
        ),
        "Réseau de Neurones (MLP Deep Learning)": (
            MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation="relu",
                alpha=1e-3,
                batch_size=512,
                learning_rate_init=1e-3,
                early_stopping=True,
                validation_fraction=0.1,
                max_iter=30,
                random_state=42,
            ),
            0.20,
        ),
        "Régression Logistique (Baseline)": (
            LogisticRegression(
                max_iter=500, class_weight="balanced", random_state=42
            ),
            0.50,
        ),
    }

    results = []
    roc_data = {}
    fitted_models = {}

    for name, (clf, threshold) in model_configs.items():
        cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

        clf.fit(X_train, y_train)
        proba = clf.predict_proba(X_test)[:, 1]
        pred = (proba >= threshold).astype(int)

        fpr, tpr, _ = roc_curve(y_test, proba)
        auc_test = roc_auc_score(y_test, proba)
        roc_data[name] = (fpr, tpr, auc_test)
        fitted_models[name] = clf

        results.append({
            "Modèle": name,
            "Seuil": threshold,
            "CV_ROC_AUC_mean": round(float(cv_scores.mean()), 4),
            "CV_ROC_AUC_std": round(float(cv_scores.std()), 4),
            "Test_ROC_AUC": round(float(auc_test), 4),
            "F1_score": round(float(f1_score(y_test, pred)), 4),
            "Precision": round(float(precision_score(y_test, pred)), 4),
            "Recall": round(float(recall_score(y_test, pred)), 4),
        })

    df_res = pd.DataFrame(results).sort_values(by="Test_ROC_AUC", ascending=False)
    df_res.to_csv(reports_dir / "comparaison_modeles.csv", index=False)
    print("=== COMPARAISON DES MODÈLES (VALIDATION CROISÉE & TEST) ===")
    print(df_res.to_string(index=False))

    # Superposition des courbes ROC
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Aléatoire (AUC = 0.5000)")
    plt.xlabel("Taux de faux positifs (1 - Spécificité)")
    plt.ylabel("Taux de vrais positifs (Sensibilité / Rappel)")
    plt.title("Superposition des courbes ROC — Prédiction du défaut de prêt")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(reports_dir / "courbes_roc.png", dpi=150)
    plt.close()

    # Sauvegarde du meilleur modèle selon Test_ROC_AUC
    best_name = df_res.iloc[0]["Modèle"]
    best_threshold = float(df_res.iloc[0]["Seuil"])
    joblib.dump(fitted_models[best_name], models_dir / "best_model.joblib")
    print(f"\nMeilleur modèle sauvegardé : {best_name} -> {models_dir / 'best_model.joblib'}")

    best_proba = fitted_models[best_name].predict_proba(X_test)[:, 1]
    best_pred = (best_proba >= best_threshold).astype(int)
    print(f"\n=== RAPPORT DE CLASSIFICATION ({best_name}, seuil={best_threshold}) ===")
    print(classification_report(y_test, best_pred, target_names=["Sain (0)", "Défaut (1)"]))


if __name__ == "__main__":
    main()
    