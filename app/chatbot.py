from pathlib import Path
import importlib.util
import joblib
import pandas as pd


def get_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, here.parent, here.parent.parent]:
        if (candidate / "src" / "predict_batch.py").exists() and (candidate / "models").exists():
            return candidate
    return here.parent


RACINE = get_project_root()
PREDICT_BATCH_PATH = RACINE / "src" / "predict_batch.py"

spec = importlib.util.spec_from_file_location("predict_batch", PREDICT_BATCH_PATH)
if spec is None or spec.loader is None:
    raise ImportError(f"Impossible de charger {PREDICT_BATCH_PATH}")
predict_batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(predict_batch)

engineer_features = predict_batch.engineer_features
apply_high_cardinality_mapping = predict_batch.apply_high_cardinality_mapping
score_events_file = predict_batch.score_events_file


def build_dossier_from_inputs(
    loan_amnt: float,
    term_months: int,
    int_rate: float,
    installment: float,
    grade: str,
    annual_inc: float,
    dti: float,
    revol_util: float,
    mort_acc: float = 10.0,
    emp_length: str = "5 years",
    home_ownership: str = "RENT",
    purpose: str = "debt_consolidation",
    credit_history_months: int = 160,
) -> pd.DataFrame:
    grade_clean = grade.strip().upper()
    if grade_clean not in {"A", "B", "C", "D", "E", "F", "G"}:
        grade_clean = "C"

    now_ym = pd.Timestamp("2016-01-01")
    earliest_ym = now_ym - pd.DateOffset(months=int(credit_history_months))

    return pd.DataFrame([{
        "loan_amnt": float(loan_amnt),
        "term": f" {int(term_months)} months",
        "int_rate": float(int_rate),
        "installment": float(installment),
        "grade": grade_clean,
        "sub_grade": f"{grade_clean}3",
        "emp_title": "Manager",
        "emp_length": emp_length,
        "home_ownership": home_ownership.strip().upper(),
        "annual_inc": float(annual_inc),
        "verification_status": "Source Verified",
        "issue_d": now_ym,
        "purpose": purpose,
        "title": purpose.replace("_", " ").capitalize(),
        "dti": float(dti),
        "earliest_cr_line": earliest_ym,
        "open_acc": 100,
        "pub_rec": 0,
        "revol_bal": 120000,
        "revol_util": float(revol_util),
        "total_acc": 240,
        "initial_list_status": "w",
        "application_type": "INDIVIDUAL",
        "mort_acc": float(mort_acc),
        "pub_rec_bankruptcies": 0.0,
    }])


def predict_dossier(dossier_df: pd.DataFrame, threshold: float = 0.50) -> tuple[float, str]:
    preprocessor = joblib.load(RACINE / "models" / "preprocessor.joblib")
    model = joblib.load(RACINE / "models" / "best_model.joblib")

    feat_df = engineer_features(dossier_df)
    feat_df = apply_high_cardinality_mapping(feat_df, {})
    X_proc = preprocessor.transform(feat_df)
    X_dense = X_proc.toarray() if hasattr(X_proc, "toarray") else X_proc
    proba = float(model.predict_proba(X_dense)[0, 1])

    if proba >= threshold:
        reco = "À risque de défaut -> Revue approfondie, réduction du montant/taux ou refus selon politique."
    else:
        reco = "Sain / Faible risque -> Parcours standard d'approbation de prêt."
    return proba, reco


def ask_float(prompt: str, default: float) -> float:
    raw = input(f"{prompt} [{default}] : ").strip().replace(",", ".")
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        print("Valeur numérique non reconnue, valeur par défaut conservée.")
        return default


def ask_int(prompt: str, default: int) -> int:
    raw = input(f"{prompt} [{default}] : ").strip()
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        print("Valeur entière non reconnue, valeur par défaut conservée.")
        return default


def interactive_file_scoring() -> str:
    default_in = RACINE / "data" / "raw" / "Classeur1.xlsx"
    if not default_in.exists() and (RACINE / "data" / "Classeur1.xlsx").exists():
        default_in = RACINE / "data" / "Classeur1.xlsx"

    raw_path = input(f"Chemin du fichier (.xlsx ou .csv) [{default_in}] : ").strip().strip('"').strip("'")
    in_path = Path(raw_path) if raw_path else default_in
    if not in_path.is_absolute():
        in_path = (RACINE / in_path).resolve()

    out_path = RACINE / "reports" / "scores_nouveaux_evenements.csv"

    try:
        df_scored = score_events_file(in_path, out_path, threshold=0.50)
    except Exception as exc:
        return f"Erreur lors du scoring du fichier : {exc}"

    counts = df_scored["categorie_recommandee"].value_counts().to_dict()
    resume = " | ".join(f"{k} : {v}" for k, v in counts.items())
    return f"Fichier scoré ({len(df_scored)} lignes) -> {out_path}\nRésumé : {resume}"


def interactive_dossier_simulation() -> str:
    print("\n--- Simulation d'un dossier emprunteur (Appuyez sur Entrée pour garder la valeur proposée) ---")
    loan_amnt = ask_float("Montant du prêt (loan_amnt)", 150000.0)
    term_months = ask_int("Durée en mois (36 ou 60)", 36)
    int_rate = ask_float("Taux d'intérêt (int_rate)", 1350.0)
    installment = ask_float("Mensualité (installment)", 38000.0)
    grade = (input("Grade (A à G) [C] : ").strip() or "C")
    annual_inc = ask_float("Revenu annuel (annual_inc)", 650000.0)
    dti = ask_float("Ratio dette/revenu (dti)", 1600.0)
    revol_util = ask_float("Utilisation crédit renouvelable (revol_util)", 550.0)

    dossier = build_dossier_from_inputs(
        loan_amnt=loan_amnt,
        term_months=term_months,
        int_rate=int_rate,
        installment=installment,
        grade=grade,
        annual_inc=annual_inc,
        dti=dti,
        revol_util=revol_util,
    )
    proba, reco = predict_dossier(dossier)
    return f"Probabilité de défaut estimée : {proba:.2%} | Recommandation : {reco}"


def answer_question(user_msg: str) -> str:
    msg = user_msg.lower().strip()

    if any(k in msg for k in ["fichier", "csv", "xlsx", "excel", "batch", "lot", "scorer"]):
        return interactive_file_scoring()

    if any(k in msg for k in ["interactif", "saisir", "formulaire", "nouveau dossier"]):
        return interactive_dossier_simulation()

    if any(k in msg for k in ["risque", "perte", "décision", "seuil"]):
        return (
            "Deux risques guident l'octroi : prêter à un demandeur défaillant (perte de crédit) "
            "ou refuser un demandeur solvable (perte d'activité)[cite: 3]. Le modèle retenu aide à "
            "identifier les profils à risque afin d'adapter la décision (refus, réduction du montant, "
            "ajustement du taux ou approbation standard)[cite: 3]."
        )

    if any(k in msg for k in ["acp", "corrélation", "variable", "composante"]):
        return (
            "L'analyse des variables a mis en évidence des corrélations fortes entre certaines "
            "caractéristiques et permis de comparer l'entraînement avec toutes les variables "
            "versus une réduction par ACP[cite: 6]."
        )

    if any(k in msg for k in ["profil", "catégorie", "grade", "dti"]):
        return (
            "L'exploration des catégories finales permet de comparer les emprunteurs prédits "
            "'Sain / Faible risque' et 'À risque de défaut' selon leur grade, leur taux, leur "
            "revenu, leur DTI et l'utilisation de leur crédit renouvelable[cite: 3, 5, 7]."
        )

    if any(k in msg for k in ["tester", "simuler", "exemple"]):
        sample = build_dossier_from_inputs(
            loan_amnt=180000,
            term_months=60,
            int_rate=1650,
            installment=44000,
            grade="E",
            annual_inc=520000,
            dti=2100,
            revol_util=650,
        )
        proba, reco = predict_dossier(sample)
        return f"Simulation exemple (Grade E, 60 mois, DTI 2100) -> Probabilité de défaut : {proba:.2%} | {reco}"

    return (
        "Commandes disponibles : 'scorer un fichier' (traiter un .xlsx/.csv), 'dossier interactif', "
        "'simuler un exemple', 'risques et seuil', 'acp et variables', 'profil des catégories', ou 'quitter'."
    )


def run_chat():
    print("=== CHATBOT D'AIDE À LA DÉCISION — CRÉDIT POUR TOUS ===")
    print("Tapez 'scorer un fichier', 'dossier interactif', ou 'quitter' pour arrêter.\n")
    while True:
        user_in = input("Conseiller > ").strip()
        if not user_in:
            continue
        if user_in.lower() in {"quitter", "exit", "quit"}:
            print("Chatbot > Session terminée.")
            break
        print(f"Chatbot > {answer_question(user_in)}\n")


if __name__ == "__main__":
    run_chat()