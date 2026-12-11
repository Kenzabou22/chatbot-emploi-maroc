"""Audit de la qualité du traitement des données (sans embeddings, sans Gemini).

Pour chaque fichier de data/raw, affiche des statistiques (nombre d'extraits, taille, extraits très courts,
caractères illisibles, doublons) et écrit tous les extraits dans data/audit/<fichier>.txt pour relecture.

Usage :  python audit_data.py            # tous les fichiers
         python audit_data.py --only reports
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import config
import ingest

BAD_CHARS = re.compile("[�□]|\\?{3,}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="ne traite que les fichiers dont le chemin contient ce texte")
    args = parser.parse_args()

    out_dir = config.PROJECT_DIR / "data" / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p for p in config.RAW_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in ingest.SUPPORTED and args.only.lower() in p.as_posix().lower()
    )
    if not files:
        print("Aucun fichier trouvé.")
        return

    seen: Counter = Counter()
    rows = []
    for path in files:
        rel = path.relative_to(config.RAW_DIR).as_posix()
        try:
            chunks = ingest.file_to_chunks(path)
        except Exception as exc:
            rows.append((rel, "ERREUR", str(exc)[:60], "", "", ""))
            continue
        texts = [c[1] for c in chunks]
        words = [len(t.split()) for t in texts]
        short = sum(1 for w in words if w < 25)
        bad = sum(1 for t in texts if BAD_CHARS.search(t))
        tables = sum(1 for t in texts if "[Tableau" in t or " — " in t)
        for t in texts:
            seen[t] += 1
        rows.append((rel, len(texts), f"{min(words, default=0)}-{max(words, default=0)}", tables, short, bad))
        with open(out_dir / (rel.replace("/", "__") + ".txt"), "w", encoding="utf-8") as f:
            for i, (page, text) in enumerate(chunks, start=1):
                f.write(f"===== extrait {i}" + (f" (page {page})" if page else "") + f" - {len(text.split())} mots =====\n{text}\n\n")

    print(f"\n{'fichier':58} {'extraits':>8} {'mots':>9} {'tableaux':>8} {'courts':>6} {'illisibles':>10}")
    for r in rows:
        print(f"{r[0][:58]:58} {str(r[1]):>8} {str(r[2]):>9} {str(r[3]):>8} {str(r[4]):>6} {str(r[5]):>10}")

    dups = sum(c - 1 for c in seen.values() if c > 1)
    print(f"\nExtraits identiques en double (tous fichiers) : {dups}")
    print(f"Extraits complets à relire dans : {out_dir}")
    print("À surveiller : 0 extrait (fichier non lu), beaucoup de 'courts', des 'illisibles', ou une erreur.")


if __name__ == "__main__":
    main()