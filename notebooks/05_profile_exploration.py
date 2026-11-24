from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split


def main():
    racine = Path(__file__).resolve().parent.parent
    processed_dir = racine / "data" / "processed"
    models_dir = racine / "models"
    reports_dir = racine / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    fichier_brut = racine / "data" / "raw" / "Classeur1.xlsx"
    if not fichier_brut.exists() and (racine / "data" / "Classeur1.xlsx").exists():
        fichier_brut = racine / "data" / "Classeur1.xlsx"

    df = pd.read_excel(fichier_brut, sheet_name="Classeur1", engine="calamine")
    df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    y = (df["loan_status"] == "Charged Off").astype(int)
    X = df.drop(columns=["loan_status"])

    # Même découpage stratifié (random_state=42, test_size=0.20) pour retrouver X_test brut
    _, X_test_raw, _, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    X_test_proc = sparse.load_npz(processed_dir / "X_test_processed.npz")
    best_model = joblib.load(models_dir / "best_model.joblib")

    proba_default = best_model.predict_proba(X_test_proc.toarray())[:, 1]
    pred_categorie = np.where(proba_default >= 0.5, "À risque de défaut (1)", "Sain / Faible risque (0)")

    df_profil = X_test_raw.copy()
    df_profil["proba_defaut"] = proba_default
    df_profil["categorie_predite"] = pred_categorie
    df_profil["defaut_reel"] = y_test.values

    print("=== RÉPARTITION DES CATÉGORIES FINALES PRÉDITES ===")
    print(df_profil["categorie_predite"].value_counts())
    print("\nTaux de défaut réel par catégorie prédite (%) :")
    print((df_profil.groupby("categorie_predite")["defaut_reel"].mean() * 100).round(2))

    cols_num = [
        c for c in ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "revol_util", "mort_acc", "proba_defaut"]
        if c in df_profil.columns
    ]
    print("\n=== MOYENNES PAR CATÉGORIE FINALE ===")
    print(df_profil.groupby("categorie_predite")[cols_num].mean().round(2).T)

    print("\n=== MÉDIANES PAR CATÉGORIE FINALE ===")
    print(df_profil.groupby("categorie_predite")[cols_num].median().round(2).T)

    if "grade" in df_profil.columns:
        print("\n=== RÉPARTITION PAR GRADE (%) ===")
        print((pd.crosstab(df_profil["categorie_predite"], df_profil["grade"], normalize="index") * 100).round(2))

    df_profil.to_csv(reports_dir / "exploration_categories_finales.csv", index=False)
    print(f"\nExport enregistré : {reports_dir / 'exploration_categories_finales.csv'}")


if __name__ == "__main__":
    main()