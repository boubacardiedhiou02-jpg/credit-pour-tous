from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def get_feature_names(preprocessor) -> list[str]:
    names = []
    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder":
            continue
        if hasattr(transformer, "get_feature_names_out"):
            out = transformer.get_feature_names_out(cols)
            names.extend(out.tolist())
        elif hasattr(transformer, "named_steps"):
            last_step = list(transformer.named_steps.values())[-1]
            if hasattr(last_step, "get_feature_names_out"):
                out = last_step.get_feature_names_out(cols)
                names.extend(out.tolist())
            else:
                names.extend([f"{name}_{c}" for c in cols])
        else:
            names.extend([f"{name}_{c}" for c in cols])
    return names


def main():
    racine = Path(__file__).resolve().parent.parent
    processed_dir = racine / "data" / "processed"
    models_dir = racine / "models"
    reports_dir = racine / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    X_train = sparse.load_npz(processed_dir / "X_train_processed.npz").toarray()
    X_test = sparse.load_npz(processed_dir / "X_test_processed.npz").toarray()
    y_train = pd.read_csv(processed_dir / "y_train.csv").squeeze().values
    y_test = pd.read_csv(processed_dir / "y_test.csv").squeeze().values

    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    feature_names = get_feature_names(preprocessor)

    # 1. Vérification des corrélations linéaires (indicateur de non-indépendance)
    n_check = min(len(feature_names), X_train.shape[1])
    df_features = pd.DataFrame(X_train[:, :n_check], columns=feature_names[:n_check])
    corr_matrix = df_features.corr()

    # Paires de variables très corrélées (|r| >= 0.75 hors diagonale)
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    high_corr_pairs = [
        (col, row, round(upper.loc[row, col], 3))
        for col in upper.columns
        for row in upper.index
        if pd.notna(upper.loc[row, col]) and abs(upper.loc[row, col]) >= 0.75
    ]
    high_corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

    print("=== 1. INDÉPENDANCE / CORRÉLATIONS (|r| >= 0.75) ===")
    print(f"Nombre de paires fortement corrélées : {len(high_corr_pairs)}")
    for v1, v2, r in high_corr_pairs[:15]:
        print(f"  {v1} <-> {v2} : r = {r}")

    # 2. Analyse en Composantes Principales (ACP)
    pca_full = PCA(random_state=42)
    pca_full.fit(X_train)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)

    n_comp_90 = int(np.argmax(cum_var >= 0.90) + 1)
    n_comp_95 = int(np.argmax(cum_var >= 0.95) + 1)

    print("\n=== 2. ANALYSE ACP (VARIANCE EXPLIQUÉE CUMULÉE) ===")
    print(f"Composantes nécessaires pour >= 90% de variance : {n_comp_90} / {X_train.shape[1]}")
    print(f"Composantes nécessaires pour >= 95% de variance : {n_comp_95} / {X_train.shape[1]}")

    # Variables contribuant le plus aux 3 premières composantes
    loadings = pd.DataFrame(
        pca_full.components_[:3].T,
        index=feature_names[: X_train.shape[1]],
        columns=["PC1", "PC2", "PC3"],
    )
    for pc in ["PC1", "PC2", "PC3"]:
        top_contrib = loadings[pc].abs().sort_values(ascending=False).head(5)
        print(f"Top 5 contributions absolues sur {pc} : {top_contrib.to_dict()}")

    # Réduction dimensionnelle retenue (ex. 90% de variance expliquée)
    pca = PCA(n_components=n_comp_90, random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    joblib.dump(pca, models_dir / "pca_90.joblib")

    # 3. Comparaison d'un modèle AVANT vs APRÈS ACP
    def eval_model(name, X_tr, X_te):
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.08,
            max_depth=8,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(X_tr, y_train)
        proba = clf.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        return {
            "Modèle": name,
            "Nb_features": X_tr.shape[1],
            "ROC_AUC": round(roc_auc_score(y_test, proba), 4),
            "F1_score": round(f1_score(y_test, pred), 4),
            "Precision": round(precision_score(y_test, pred), 4),
            "Recall": round(recall_score(y_test, pred), 4),
        }

    res_full = eval_model("Sans ACP (Toutes variables)", X_train, X_test)
    res_pca = eval_model(f"Avec ACP ({n_comp_90} composantes)", X_train_pca, X_test_pca)

    df_comp = pd.DataFrame([res_full, res_pca])
    df_comp.to_csv(reports_dir / "comparaison_acp.csv", index=False)

    print("\n=== 3. COMPARAISON AVANT / APRÈS ACP ===")
    print(df_comp.to_string(index=False))


if __name__ == "__main__":
    main()

# Corrélations et redondances : 9 paires de variables sont 
# fortement corrélées ($\vert{}r\vert{} \ge 0{,}75$),
#  mêlant effets mécaniques liés au One-Hot Encoding
#  (initial_list_status, home_ownership, application_type) et
#  doublons métier (grade/sub_grade, loan_amnt/installment,
#  title/purpose).Synthèse par ACP : 
# 23 composantes sur 140 suffisent à capter
#  $\ge 90\%$ de la variance (33 pour $\ge 95\%$), 
# structurées autour de trois axes : notation et volume du prêt
#  (PC1), historique de crédit (PC2), et incidents/faillites 
# (PC3).Arbitrage performance / dimension : Bien que l'ACP 
# divise la dimensionnalité par 6, elle entraîne une légère 
# baisse sur toutes les métriques (ROC_AUC passant de 0,7258 
# à 0,7123, F1-score de 0,4401 à 0,4263). Conserver les 
# variables d'origine (après suppression des
#  doublons explicites) reste donc plus performant pour 
# prédire le défaut de paiement.