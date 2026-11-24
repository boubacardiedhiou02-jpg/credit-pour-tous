from pathlib import Path
import json
import re
import joblib
import numpy as np
import pandas as pd


def get_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, here.parent, here.parent.parent]:
        if (candidate / "models").exists():
            return candidate
    return here.parent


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

    if "loan_status" in data.columns:
        data = data.drop(columns=["loan_status"])

    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = data[col].astype("string").str.strip()

    data["term_months"] = data["term"].apply(parse_term_months) if "term" in data.columns else np.nan
    data["emp_length_years"] = data["emp_length"].apply(parse_emp_length) if "emp_length" in data.columns else np.nan

    if "issue_d" in data.columns and "earliest_cr_line" in data.columns:
        issue_dt = pd.to_datetime(data["issue_d"], errors="coerce")
        earliest_dt = pd.to_datetime(data["earliest_cr_line"], errors="coerce")
        data["credit_history_months"] = (
            (issue_dt.dt.year - earliest_dt.dt.year) * 12
            + (issue_dt.dt.month - earliest_dt.dt.month)
        ).astype("float64")

    grades = ["A", "B", "C", "D", "E", "F", "G"]
    grade_map = {g: i + 1 for i, g in enumerate(grades)}
    data["grade_num"] = data["grade"].map(grade_map).astype("float64") if "grade" in data.columns else np.nan

    sub_grades = [f"{g}{n}" for g in grades for n in range(1, 6)]
    sub_grade_map = {sg: i + 1 for i, sg in enumerate(sub_grades)}
    data["sub_grade_num"] = data["sub_grade"].map(sub_grade_map).astype("float64") if "sub_grade" in data.columns else np.nan

    cols_to_drop = [c for c in ["term", "emp_length", "issue_d", "earliest_cr_line"] if c in data.columns]
    return data.drop(columns=cols_to_drop)


def apply_high_cardinality_mapping(df: pd.DataFrame, top_values_map: dict) -> pd.DataFrame:
    out = df.copy()
    for col, allowed_vals in top_values_map.items():
        if col in out.columns:
            allowed_set = set(allowed_vals)
            out[col] = out[col].fillna("Missing").apply(
                lambda x: x if x in allowed_set or x == "Missing" else "Other"
            )
    return out


def score_events_file(input_path: Path, output_path: Path, threshold: float = 0.50) -> pd.DataFrame:
    racine = get_project_root()
    models_dir = racine / "models"

    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    model = joblib.load(models_dir / "best_model.joblib")

    top_map_path = models_dir / "top_values_map.json"
    top_values_map = json.loads(top_map_path.read_text(encoding="utf-8")) if top_map_path.exists() else {}

    if not input_path.exists():
        raise FileNotFoundError(f"Fichier d'événements introuvable : {input_path}")

    if input_path.suffix.lower() in {".xlsx", ".xls"}:
        xls = pd.ExcelFile(input_path)
        sheet = "Classeur1" if "Classeur1" in xls.sheet_names else xls.sheet_names[0]
        raw_df = pd.read_excel(xls, sheet_name=sheet)
    elif input_path.suffix.lower() == ".csv":
        raw_df = pd.read_csv(input_path)
    else:
        raise ValueError(f"Format non supporté : {input_path.suffix}")

    features_df = engineer_features(raw_df)
    features_df = apply_high_cardinality_mapping(features_df, top_values_map)

    X_proc = preprocessor.transform(features_df)
    X_dense = X_proc.toarray() if hasattr(X_proc, "toarray") else X_proc

    proba_default = model.predict_proba(X_dense)[:, 1]
    pred_default = (proba_default >= threshold).astype(int)

    result_df = raw_df.copy()
    result_df["proba_defaut"] = np.round(proba_default, 4)
    result_df["prediction_defaut"] = pred_default
    result_df["categorie_recommandee"] = np.where(
        pred_default == 1,
        "À risque de défaut (revue / ajustement)",
        "Sain / Faible risque (approbation standard)",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)
    return result_df


if __name__ == "__main__":
    racine = get_project_root()
    exemple_entree = racine / "data" / "raw" / "Classeur1.xlsx"
    if not exemple_entree.exists() and (racine / "data" / "Classeur1.xlsx").exists():
        exemple_entree = racine / "data" / "Classeur1.xlsx"
    exemple_sortie = racine / "reports" / "scores_nouveaux_evenements.csv"
    df_scored = score_events_file(exemple_entree, exemple_sortie, threshold=0.50)
    print(f"Scoring terminé : {len(df_scored)} lignes -> {exemple_sortie}")
    print(df_scored["categorie_recommandee"].value_counts())