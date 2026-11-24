from pathlib import Path
import importlib.util
import joblib
import pandas as pd
import streamlit as st


def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, here.parent, here.parent.parent, here.parent.parent.parent]:
        if (candidate / "models").exists():
            return candidate
    return here.parent


def find_predict_batch_file(root: Path) -> Path:
    candidates = [
        root / "src" / "predict_batch.py",
        root / "notebooks" / "src" / "predict_batch.py",
        Path(__file__).resolve().parent.parent / "src" / "predict_batch.py",
    ]
    for path in candidates:
        if path.exists():
            return path.resolve()
    raise FileNotFoundError("Fichier predict_batch.py introuvable dans src/ ou notebooks/src/.")


def load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Impossible de charger {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RACINE = find_project_root()
PREDICT_BATCH_PATH = find_predict_batch_file(RACINE)
predict_batch = load_module("predict_batch", PREDICT_BATCH_PATH)

engineer_features = predict_batch.engineer_features
apply_high_cardinality_mapping = predict_batch.apply_high_cardinality_mapping
score_events_file = predict_batch.score_events_file

chatbot_candidate = Path(__file__).resolve().with_name("chatbot.py")
chatbot_mod = load_module("chatbot_cli", chatbot_candidate) if chatbot_candidate.exists() else None


def build_dossier_fallback(
    loan_amnt: float,
    term_months: int,
    int_rate: float,
    installment: float,
    grade: str,
    annual_inc: float,
    dti: float,
    revol_util: float,
) -> pd.DataFrame:
    grade_clean = grade.strip().upper()
    if grade_clean not in {"A", "B", "C", "D", "E", "F", "G"}:
        grade_clean = "C"
    now_ym = pd.Timestamp("2016-01-01")
    earliest_ym = now_ym - pd.DateOffset(months=160)
    return pd.DataFrame([{
        "loan_amnt": float(loan_amnt),
        "term": f" {int(term_months)} months",
        "int_rate": float(int_rate),
        "installment": float(installment),
        "grade": grade_clean,
        "sub_grade": f"{grade_clean}3",
        "emp_title": "Manager",
        "emp_length": "5 years",
        "home_ownership": "RENT",
        "annual_inc": float(annual_inc),
        "verification_status": "Source Verified",
        "issue_d": now_ym,
        "purpose": "debt_consolidation",
        "title": "Debt consolidation",
        "dti": float(dti),
        "earliest_cr_line": earliest_ym,
        "open_acc": 100,
        "pub_rec": 0,
        "revol_bal": 120000,
        "revol_util": float(revol_util),
        "total_acc": 240,
        "initial_list_status": "w",
        "application_type": "INDIVIDUAL",
        "mort_acc": 10.0,
        "pub_rec_bankruptcies": 0.0,
    }])


def predict_dossier_fallback(dossier_df: pd.DataFrame, threshold: float = 0.50) -> tuple[float, str]:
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


def answer_question_fallback(msg: str) -> str:
    q = msg.lower().strip()
    if any(k in q for k in ["risque", "perte", "décision", "seuil"]):
        return (
            "Deux risques guident l'octroi : prêter à un demandeur défaillant (perte de crédit) "
            "ou refuser un demandeur solvable (perte d'activité)[cite: 3]. Le modèle aide à "
            "identifier les profils à risque pour adapter la décision[cite: 3]."
        )
    if any(k in q for k in ["acp", "corrélation", "variable", "composante"]):
        return (
            "L'analyse a mis en évidence des corrélations fortes et comparé l'entraînement avec "
            "toutes les variables versus une réduction dimensionnelle par ACP[cite: 6]."
        )
    if any(k in q for k in ["profil", "catégorie", "grade", "dti"]):
        return (
            "L'exploration des catégories finales compare les dossiers prédits 'Sain / Faible risque' "
            "et 'À risque de défaut' selon le grade, le taux, le revenu, le DTI et l'utilisation du crédit[cite: 3, 5, 7]."
        )
    return "Posez une question sur les 'risques et seuil', 'acp et variables' ou 'profil des catégories'."


build_dossier_fn = getattr(chatbot_mod, "build_dossier_from_inputs", build_dossier_fallback)
predict_dossier_fn = getattr(chatbot_mod, "predict_dossier", predict_dossier_fallback)
answer_question_fn = getattr(chatbot_mod, "answer_question", answer_question_fallback)

st.set_page_config(page_title="Crédit pour Tous — Assistant Décisionnel IA", layout="wide")
st.title("Crédit pour Tous — Assistant d'Aide à la Décision")
st.caption("Interface back-office d'aide aux conseillers : questions, simulation de dossier et scoring de fichiers d'événements[cite: 2, 6, 7].")

tab_chat, tab_simu, tab_batch = st.tabs([
    "1. Chatbot Conseiller",
    "2. Simulation d'un Dossier",
    "3. Scoring d'un Fichier d'Événements",
])

with tab_chat:
    st.subheader("Questions sur le projet et la décision")
    question = st.text_input("Saisissez votre question", key="chat_input")
    if st.button("Envoyer", key="btn_chat"):
        if question.strip():
            st.info(answer_question_fn(question))
        else:
            st.warning("Merci d'entrer une question.")

with tab_simu:
    st.subheader("Évaluer le risque de défaut d'un demandeur")
    col1, col2 = st.columns(2)
    with col1:
        loan_amnt = st.number_input("Montant du prêt demandé (loan_amnt)", min_value=1000.0, value=150000.0, step=5000.0)
        term_months = st.selectbox("Durée du prêt (mois)", options=[36, 60], index=0)
        int_rate = st.number_input("Taux d'intérêt (int_rate)", min_value=1.0, value=1350.0, step=10.0)
        installment = st.number_input("Mensualité (installment)", min_value=10.0, value=38000.0, step=500.0)
    with col2:
        grade = st.selectbox("Grade de prêt", options=["A", "B", "C", "D", "E", "F", "G"], index=2)
        annual_inc = st.number_input("Revenu annuel autodéclaré (annual_inc)", min_value=0.0, value=650000.0, step=10000.0)
        dti = st.number_input("Ratio dette/revenu (dti)", min_value=0.0, value=1600.0, step=50.0)
        revol_util = st.number_input("Taux d'utilisation renouvelable (revol_util)", min_value=0.0, value=550.0, step=10.0)

    if st.button("Calculer le score de risque", key="btn_simu"):
        dossier = build_dossier_fn(
            loan_amnt=loan_amnt,
            term_months=int(term_months),
            int_rate=int_rate,
            installment=installment,
            grade=grade,
            annual_inc=annual_inc,
            dti=dti,
            revol_util=revol_util,
        )
        proba, reco = predict_dossier_fn(dossier, threshold=0.50)
        st.metric("Probabilité estimée de défaut", f"{proba:.2%}")
        if proba >= 0.50:
            st.error(reco)
        else:
            st.success(reco)

with tab_batch:
    st.subheader("Traiter un nouveau fichier d'événements (.csv ou .xlsx)")
    uploaded = st.file_uploader("Charger un fichier au format Crédit pour Tous", type=["csv", "xlsx"])
    if uploaded is not None and st.button("Lancer le scoring du lot", key="btn_batch"):
        tmp_in = RACINE / "data" / "processed" / f"upload_{uploaded.name}"
        tmp_out = RACINE / "reports" / f"scored_{Path(uploaded.name).stem}.csv"
        tmp_in.parent.mkdir(parents=True, exist_ok=True)
        tmp_in.write_bytes(uploaded.getbuffer())
        df_res = score_events_file(tmp_in, tmp_out, threshold=0.50)
        st.success(f"Scoring terminé sur {len(df_res)} lignes -> {tmp_out}")
        cols_preview = [c for c in ["loan_amnt", "grade", "proba_defaut", "categorie_recommandee"] if c in df_res.columns]
        st.dataframe(df_res[cols_preview].head(20))