from pathlib import Path
import pandas as pd


def get_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, here.parent, here.parent.parent]:
        if (candidate / "data").exists():
            return candidate
    return here.parent


def main():
    racine = get_project_root()
    fichier = racine / "data" / "raw" / "Classeur1.xlsx"
    if not fichier.exists() and (racine / "data" / "Classeur1.xlsx").exists():
        fichier = racine / "data" / "Classeur1.xlsx"

    if not fichier.exists():
        raise FileNotFoundError(f"Fichier introuvable : {fichier.resolve()}")

    df = pd.read_excel(fichier, sheet_name="Classeur1", engine="calamine")

    print("\n===== APERÇU DE LA BASE =====")
    print(df.head())

    print("\n===== DIMENSIONS =====")
    print(f"Nombre de lignes : {df.shape[0]}")
    print(f"Nombre de colonnes : {df.shape[1]}")

    print("\n===== TYPES DE DONNÉES =====")
    print(df.dtypes)

    print("\n===== VALEURS MANQUANTES =====")
    manquants = df.isnull().sum()
    print(manquants[manquants > 0].sort_values(ascending=False))

    print("\n===== DOUBLONS =====")
    # Conversion en object avant duplicated() pour éviter la lenteur d'encodage Arrow
    nb_doublons = int(df.astype(object).duplicated().sum())
    print(f"Nombre de doublons : {nb_doublons}")

    print("\n===== RÉPARTITION DE LA VARIABLE CIBLE =====")
    print(df["loan_status"].value_counts(dropna=False))
    print("\n===== RÉPARTITION EN % =====")
    print((df["loan_status"].value_counts(normalize=True, dropna=False) * 100).round(2))

    print("\n===== EXPLORATION TERMINÉE =====")


if __name__ == "__main__":
    main()