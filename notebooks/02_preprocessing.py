from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def parse_emp_length(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if "10+" in s:
        return 10.0
    if "< 1" in s or "<1" in s:
        return 0.0
    match = re.search(r"\d+", s)
    return float(match.group()) if match else np.nan


def parse_term_months(val):
    if pd.isna(val):
        return np.nan
    match = re.search(r"\d+", str(val))
    return float(match.group()) if match else np.nan


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    # Nettoyage des chaînes de caractères sur les colonnes texte clés
    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = data[col].astype("string").str.strip()

    # Durée du prêt en mois et ancienneté d'emploi en années
    data["term_months"] = data["term"].apply(parse_term_months)
    data["emp_length_years"] = data["emp_length"].apply(parse_emp_length)

    # Ancienneté de crédit en mois (entre earliest_cr_line et issue_d)
    issue_dt = pd.to_datetime(data["issue_d"], errors="coerce")
    earliest_dt = pd.to_datetime(data["earliest_cr_line"], errors="coerce")
    data["credit_history_months"] = (
        (issue_dt.dt.year - earliest_dt.dt.year) * 12
        + (issue_dt.dt.month - earliest_dt.dt.month)
    ).astype("float64")

    # Encodage ordinal hiérarchique pour grade et sub_grade
    grades = ["A", "B", "C", "D", "E", "F", "G"]
    grade_map = {g: i + 1 for i, g in enumerate(grades)}
    data["grade_num"] = data["grade"].map(grade_map).astype("float64")

    sub_grades = [f"{g}{n}" for g in grades for n in range(1, 6)]
    sub_grade_map = {sg: i + 1 for i, sg in enumerate(sub_grades)}
    data["sub_grade_num"] = data["sub_grade"].map(sub_grade_map).astype("float64")

    # Suppression des colonnes brutes remplacées ou à cardinalité extrême non filtrée
    cols_to_drop = [c for c in ["term", "emp_length", "issue_d", "earliest_cr_line"] if c in data.columns]
    data = data.drop(columns=cols_to_drop)

    return data


def limit_high_cardinality(train_s: pd.Series, test_s: pd.Series, top_n: int = 30):
    top_values = set(train_s.dropna().value_counts().head(top_n).index)
    tr = train_s.fillna("Missing").apply(lambda x: x if x in top_values or x == "Missing" else "Other")
    te = test_s.fillna("Missing").apply(lambda x: x if x in top_values or x == "Missing" else "Other")
    return tr, te


def main():
    racine = Path(__file__).resolve().parent.parent
    fichier_brut = racine / "data" / "raw" / "Classeur1.xlsx"
    if not fichier_brut.exists() and (racine / "data" / "Classeur1.xlsx").exists():
        fichier_brut = racine / "data" / "Classeur1.xlsx"

    if not fichier_brut.exists():
        raise FileNotFoundError(f"Fichier introuvable : {fichier_brut.resolve()}")

    processed_dir = racine / "data" / "processed"
    models_dir = racine / "models"
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(fichier_brut, sheet_name="Classeur1", engine="calamine")

    # Filtrage sur les statuts connus et création de la cible binaire
    df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    y = (df["loan_status"] == "Charged Off").astype(int)
    X = df.drop(columns=["loan_status"])

    X = engineer_features(X)

    # Découpage stratifié Train / Test (80% / 20%) avant tout fit
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Limitation de cardinalité sur emp_title et title à partir du train uniquement
    for high_card_col, top_k in [("emp_title", 30), ("title", 20)]:
        if high_card_col in X_train.columns:
            X_train[high_card_col], X_test[high_card_col] = limit_high_cardinality(
                X_train[high_card_col], X_test[high_card_col], top_n=top_k
            )

    num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols),
    ])

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # Sauvegarde des matrices traitées, cibles et préprocesseur
    sparse.save_npz(processed_dir / "X_train_processed.npz", sparse.csr_matrix(X_train_proc))
    sparse.save_npz(processed_dir / "X_test_processed.npz", sparse.csr_matrix(X_test_proc))
    y_train.to_csv(processed_dir / "y_train.csv", index=False)
    y_test.to_csv(processed_dir / "y_test.csv", index=False)
    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")

    print("===== PRÉTRAITEMENT TERMINÉ =====")
    print(f"X_train transformé : {X_train_proc.shape}")
    print(f"X_test transformé  : {X_test_proc.shape}")
    print(f"Taux de défaut train : {y_train.mean() * 100:.2f}% | test : {y_test.mean() * 100:.2f}%")


if __name__ == "__main__":
    main()

# Votre prétraitement a bien abouti :X_train transformé : 316 824 
# lignes × 140 colonnes.X_test transformé : 79 206 lignes × 140 colonnes.
# Stratification réussie : le taux de défaut (Charged Off) est 
# identique à 19,61 % sur l'entraînement et sur le test. 
