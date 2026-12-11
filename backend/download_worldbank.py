"""Télécharge des indicateurs emploi/chômage du Maroc depuis l'API de la Banque mondiale.

Les fichiers CSV sont écrits dans data/raw/worldbank/ puis indexés par ingest.py.
Usage :  python download_worldbank.py
"""
import csv
import sys

import requests

import config

COUNTRY = "MAR"
INDICATORS = {
    "SL.UEM.TOTL.ZS": "Taux de chômage total (% de la population active, estimation OIT)",
    "SL.UEM.TOTL.FE.ZS": "Taux de chômage des femmes (% de la population active féminine, estimation OIT)",
    "SL.UEM.TOTL.MA.ZS": "Taux de chômage des hommes (% de la population active masculine, estimation OIT)",
    "SL.UEM.1524.ZS": "Taux de chômage des jeunes de 15 à 24 ans (% de la population active, estimation OIT)",
    "SL.UEM.ADVN.ZS": "Chômage parmi les personnes ayant un niveau d'éducation avancé (% de la population active avancée)",
    "SL.TLF.CACT.ZS": "Taux d'activité (% de la population de 15 ans et plus, estimation OIT)",
    "SL.EMP.TOTL.SP.ZS": "Ratio emploi/population (% de la population de 15 ans et plus, estimation OIT)",
    "SL.TLF.TOTL.IN": "Population active totale (nombre de personnes)",
    "NY.GDP.MKTP.KD.ZG": "Croissance du PIB (% annuel)",
}


def fetch(code: str) -> list[dict]:
    url = f"https://api.worldbank.org/v2/country/{COUNTRY}/indicator/{code}"
    response = requests.get(url, params={"format": "json", "per_page": 200}, timeout=60)
    response.raise_for_status()
    payload = response.json()
    if len(payload) < 2 or not payload[1]:
        return []
    rows = []
    for item in payload[1]:
        if item.get("value") is None:
            continue
        rows.append({"annee": int(item["date"]), "valeur": round(float(item["value"]), 3)})
    rows.sort(key=lambda r: r["annee"], reverse=True)
    return rows


def main() -> int:
    out_dir = config.RAW_DIR / "worldbank"
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    for code, label in INDICATORS.items():
        try:
            rows = fetch(code)
        except Exception as exc:  # réseau, API...
            print(f"[ERREUR] {code}: {exc}")
            continue
        if not rows:
            print(f"[VIDE]   {code}: aucune donnée")
            continue
        path = out_dir / f"wb_{code.replace('.', '_')}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["pays", "indicateur", "code", "annee", "valeur"])
            for r in rows:
                writer.writerow(["Maroc", label, code, r["annee"], r["valeur"]])
        print(f"[OK]     {code}: {len(rows)} années -> {path.name}")
        ok += 1
    print(f"\n{ok}/{len(INDICATORS)} indicateurs téléchargés dans {out_dir}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
