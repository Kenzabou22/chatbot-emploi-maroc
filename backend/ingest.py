"""Ingestion : lit les documents de data/raw, les découpe en chunks, calcule les
embeddings et remplit la base vectorielle ChromaDB (data/chroma_db).

Usage :
    python ingest.py            # ajoute / met à jour les fichiers (relançable à volonté)
    python ingest.py --reset    # efface la base et repart de zéro
"""
import argparse
import hashlib
import re
from pathlib import Path

import config

SUPPORTED = {".pdf", ".docx", ".xlsx", ".xls", ".csv", ".txt", ".md"}
EMPTY_VALUES = {"", "nan", "NaN", "None", "NaT"}


# --------------------------------------------------------------------------- #
# Utilitaires texte
# --------------------------------------------------------------------------- #
def clean_text(text: str) -> str:
    text = text.replace("­", "")  # trait d'union conditionnel
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    """Découpe en chunks d'environ `size` mots en gardant les lignes entières
    (important pour ne pas casser les lignes de tableaux), avec chevauchement."""
    size = size or config.CHUNK_WORDS
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    overlap = min(overlap, size - 1)

    lines: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        words = line.split()
        if len(words) > size:  # ligne géante : on la coupe
            step = max(size - overlap, 1)
            for i in range(0, len(words), step):
                lines.append(" ".join(words[i : i + size]))
        else:
            lines.append(line)

    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for line in lines:
        n = len(line.split())
        if current and count + n > size:
            chunks.append("\n".join(current))
            keep: list[str] = []
            kept = 0
            for prev in reversed(current):
                pn = len(prev.split())
                if kept + pn > overlap:
                    break
                keep.insert(0, prev)
                kept += pn
            current, count = keep, kept
        current.append(line)
        count += n
    if current:
        chunks.append("\n".join(current))
    return [c for c in chunks if len(c.split()) >= 8]


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def table_to_text(rows: list[list]) -> str:
    """Transforme un tableau en lignes lisibles : « en-tête: valeur; en-tête: valeur »."""
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows if r]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    if len(rows) < 2:
        return "[Tableau] " + " | ".join(rows[0])
    header = rows[0]
    out = ["[Tableau] colonnes : " + " | ".join(h for h in header if h)]
    for r in rows[1:]:
        parts = []
        for j, cell in enumerate(r):
            if not cell:
                continue
            h = header[j] if j < len(header) else ""
            parts.append(f"{h}: {cell}" if h else cell)
        if parts:
            out.append("; ".join(parts))
    return "\n".join(out)


_PDF_NUM = re.compile(r"^[-–]?\d[\d.,]*%?$|^--$")
_INDICATOR = re.compile(r"taux|\(%\)|milliers|personnes|population|main-d", re.IGNORECASE)
# Tableau régional de l'EMO : l'en-tête du PDF est illisible (cellules fusionnées), mais l'ordre des 6 colonnes
# est fixe (vérifié : Ensemble = 41,8 / 37,3 / 10,8 / 16,6 / 17,1 / 22,5 dans la note T1 2026).
_EMO_REGIONAL_COLS = [
    "participation à la main-d'œuvre (%)",
    "emploi contre revenu (%)",
    "chômage strict (%)",
    "chômage strict + sous-emploi lié à la durée du travail (%)",
    "chômage strict + main-d'œuvre potentielle (%)",
    "taux composite de sous-utilisation de la main-d'œuvre (%)",
]
_SKIP_LINES = ("NOTE D'INFORMATION SUR", "Les données chiffrées", "peut se trouver", "Source")


def _pdf_page_lines(page, tol: float = 4.0) -> list[str]:
    """Reconstruit les lignes d'une page à partir de la position des mots.
    Beaucoup plus fiable que find_tables() pour les tableaux du HCP (cellules fusionnées)."""
    words = sorted(page.get_text("words"), key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows, current, cy = [], [], None
    for w in words:
        y = (w[1] + w[3]) / 2
        if cy is not None and abs(y - cy) <= tol:
            current.append(w)
            cy = sum((x[1] + x[3]) / 2 for x in current) / len(current)
        else:
            if current:
                rows.append(current)
            current, cy = [w], y
    if current:
        rows.append(current)
    return [fix_hcp_text(" ".join(x[4] for x in sorted(r, key=lambda w: w[0]))) for r in rows]


def _split_row(line: str) -> tuple[str, list[str]]:
    """« 45 ans et plus 35,9 41,9 38,0 » -> ("45 ans et plus", ["35,9", "41,9", "38,0"])."""
    tokens = line.split()
    i = len(tokens)
    while i > 0 and _PDF_NUM.match(tokens[i - 1]):
        i -= 1
    return " ".join(tokens[:i]), tokens[i:]


def _num_count(line: str) -> int:
    return sum(1 for t in line.split() if _PDF_NUM.match(t))


def _is_data_row(line: str) -> bool:
    label, values = _split_row(line)
    return bool(label) and len(values) >= 2


def pdf_table_chunks(lines: list[str], tag: str, rows_per_chunk: int = 8) -> list[str]:
    """Transforme une page de tableau en lignes autonomes, par exemple :
    « Indicateurs de la sous-utilisation (%) > Taux de chômage strict > Selon l'âge > 15-24 ans — Urbain 38,0 ; Rural 17,2 ; Ensemble 29,2 »"""
    lines = [
        l for l in lines if l and not l.startswith(_SKIP_LINES) and not re.fullmatch(r"-\s*\d+\s*-", l)
    ]
    first = next((i for i, l in enumerate(lines) if _is_data_row(l)), None)
    if first is None:
        return []
    head = lines[:first]

    # Noms de colonnes : dernière ligne d'en-tête sans chiffres, avec autant de mots que de valeurs
    cols: list[str] = []
    section = ""
    n_values = len(_split_row(lines[first])[1])
    if head and _num_count(head[-1]) == 0 and len(head[-1].split()) == n_values:
        cols = head.pop().split()
    elif head and _num_count(head[-1]) == 0 and len(head[-1].split()) <= 4:
        section = head.pop()  # ex. « Les deux milieux » placé avant la première ligne de données
    if not cols and n_values == 6 and "Taux participation" in " ".join(head) and "composite" in " ".join(head):
        cols = _EMO_REGIONAL_COLS
        head = head[:3]  # titre seulement : l'en-tête brut est illisible
    title = " ".join(" ".join(head).split()[:90])

    out: list[str] = []
    indicator = sub = ""
    for line in lines[first:]:
        label, values = _split_row(line)
        if label and len(values) >= 2:
            if sub and _INDICATOR.search(label):
                sub = ""  # nouvel indicateur : la sous-section précédente est terminée
            values = ["n.d." if v == "--" else v for v in values]
            if cols and len(cols) == len(values):
                rendered = " ; ".join(f"{c} {v}" for c, v in zip(cols, values))
            else:
                rendered = " | ".join(values)
            path = [x for x in (section, indicator if sub else "", sub, label) if x]
            out.append(" > ".join(path) + " — " + rendered)
            if not sub:
                indicator = label
        elif _num_count(line) == 0:
            if line.lower().startswith("selon"):
                sub = line
            else:
                section, sub, indicator = line, "", ""

    header = f"[Tableau] {title}" + ("" if cols else " (valeurs dans l'ordre des colonnes ci-dessus)")
    return [
        f"{tag}\n{header}\n" + "\n".join(out[i : i + rows_per_chunk]) for i in range(0, len(out), rows_per_chunk)
    ]


def pdf_chunks(path: Path) -> list[tuple[int, str]]:
    """Retourne [(page, chunk)] : texte découpé + tableaux convertis en lignes lisibles."""
    try:
        import pymupdf as fitz  # nom actuel de PyMuPDF
    except ImportError:
        import fitz  # anciennes versions

    tag = f"[Document : {path.stem}]"  # le nom du fichier indique la période
    out: list[tuple[int, str]] = []
    total_chars = 0
    with fitz.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            lines = _pdf_page_lines(page)
            if sum(1 for l in lines if _is_data_row(l)) >= 6:  # page de tableau
                chunks = pdf_table_chunks(lines, tag)
                if chunks:
                    total_chars += sum(len(c) for c in chunks)
                    out.extend((number, c) for c in chunks)
                    continue
            paragraphs = []
            for b in page.get_text("blocks", sort=True):
                if b[6] != 0:  # 0 = bloc de texte
                    continue
                text = " ".join(b[4].split())
                tokens = text.split()
                if len(tokens) >= 3 and sum(1 for t in tokens if _PDF_NUM.match(t)) / len(tokens) >= 0.6:
                    continue  # valeurs de graphiques, sans contexte
                if not text or text.startswith(_SKIP_LINES[0]) or re.fullmatch(r"-\s*\d+\s*-", text):
                    continue
                paragraphs.append(fix_hcp_text(text))
            text = clean_text("\n".join(paragraphs))
            total_chars += len(text)
            out.extend((number, f"{tag}\n{c}") for c in split_text(text))

    if total_chars < 200:
        print(f"   [!] {path.name} semble être un PDF scanné (pas de texte). Il faut un OCR, fichier ignoré.")
        return []
    return out


# --------------------------------------------------------------------------- #
# Word (.docx) : notes d'information du HCP
# --------------------------------------------------------------------------- #
_NUM = re.compile(r"^[\d\s .,\-–+%]+$")


def fix_hcp_text(text: str) -> str:
    """Corrige des coquilles fréquentes des .docx du HCP (espaces manquants)."""
    text = re.sub(r"(\d)\s*(er|ème|eme|e)?\s*trimestre\s*(?:de\s*)?(\d{4})", r"\1\2 trimestre de \3", text)
    text = re.sub(r"%(?=[A-Za-zÀ-ÿ])", "% ", text)
    return text.replace(" ", " ").strip()


def docx_table_lines(rows: list[list[str]]) -> tuple[str, list[str]]:
    """Convertit un tableau HCP en lignes autonomes.

    Gère les en-têtes à deux niveaux (période, puis Urbain / Rural / Ensemble), les lignes de
    section fusionnées (« Activité », « • Selon l'âge ») et produit par exemple :
    « Taux de chômage (en %) > Selon l'âge > 15-24 ans — 1er trimestre de 2025 (Urbain 46,9 ; Rural 25,5 ; Ensemble 37,7) »
    """
    rows = [[fix_hcp_text(c) for c in r] for r in rows if r]
    title = ""
    while rows and len(rows[0]) > 1 and len(set(rows[0])) == 1 and rows[0][0] and not _NUM.match(rows[0][0]):
        title = rows.pop(0)[0]  # ligne de titre fusionnée en tête de tableau
    header_rows = []
    while rows and rows[0] and rows[0][0] == "" and len(rows[0]) > 1:
        header_rows.append(rows.pop(0))
    if not header_rows:
        return title, table_to_text(rows).splitlines()

    n_cols = len(header_rows[0])
    labels = [tuple(h[j] for h in header_rows if j < len(h) and h[j]) for j in range(n_cols)]

    def render(values: list[str]) -> str:
        groups: dict[tuple, list[str]] = {}
        for j in range(1, min(n_cols, len(values) + 1)):
            v = values[j - 1]
            if v == "":
                continue
            lab = labels[j]
            prefix, last = lab[:-1], (lab[-1] if lab else f"col{j}")
            groups.setdefault(prefix, []).append(f"{last} {v}")
        parts = []
        for prefix, items in groups.items():
            parts.append(f"{' '.join(prefix)} ({' ; '.join(items)})" if prefix else " ; ".join(items))
        return " ; ".join(parts)

    lines: list[str] = []
    section = indicator = subsection = ""
    for r in rows:
        label = r[0]
        cells = r[1:]
        if not label:
            continue
        if len(set(r)) == 1:  # ligne fusionnée = titre de section
            if label.startswith("•"):
                subsection = label.lstrip("• ").strip()
            else:
                section, subsection, indicator = label, "", ""
            continue
        if not any(_NUM.match(c) for c in cells):
            continue
        # Une ligne de données : après une sous-section, elle appartient à l'indicateur précédent
        path = [x for x in (section, indicator if subsection else "", subsection, label) if x]
        lines.append(" > ".join(path) + " — " + render(cells))
        if not subsection:
            indicator = label
    return title, lines


def docx_blocks(path: Path) -> list[tuple]:
    """Blocs du document dans l'ordre : ("text", texte) ou ("table", titre, lignes)."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(path)
    blocks: list[tuple] = []
    last_title = ""
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = fix_hcp_text(Paragraph(child, doc).text)
            if text:
                blocks.append(("text", text))
                last_title = text
        elif tag == "tbl":
            rows = [[c.text.replace("\n", " ").strip() for c in row.cells] for row in Table(child, doc).rows]
            table_title, lines = docx_table_lines(rows)
            if lines:
                blocks.append(("table", (table_title or last_title)[:200], lines))
    return blocks


def docx_chunks(path: Path, rows_per_chunk: int = 6) -> list[tuple[int, str]]:
    tag = f"[Document : {path.stem}]"  # le nom du fichier indique la période (ex. emploi_t1_2025_fr)
    out: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            out.extend((0, f"{tag}\n{c}") for c in split_text(clean_text("\n".join(buffer))))
            buffer.clear()

    for block in docx_blocks(path):
        if block[0] == "text":
            buffer.append(block[1])
        else:
            flush()
            _, title, lines = block
            for i in range(0, len(lines), rows_per_chunk):
                body = "\n".join(lines[i : i + rows_per_chunk])
                out.append((0, f"{tag}\n[Tableau] {title}\n{body}"))
    flush()
    return out


# --------------------------------------------------------------------------- #
# Excel / CSV
# --------------------------------------------------------------------------- #
def _is_empty(value) -> bool:
    return str(value).strip() in EMPTY_VALUES


def _fmt(value) -> str:
    """2023.0 -> 2023 (Excel lit souvent les entiers comme des flottants)."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def df_to_chunks(df, label: str, rows_per_chunk: int = 12) -> list[str]:
    """Transforme un DataFrame en chunks de lignes « colonne: valeur; colonne: valeur »."""
    df = df.dropna(how="all").dropna(axis=1, how="all")
    cols = []
    for c in df.columns:
        name = _fmt(c)
        cols.append("" if name.lower() in ("nan", "none") or name.startswith("Unnamed") else name)

    lines = []
    for values in df.itertuples(index=False):
        parts = []
        for col, val in zip(cols, values):
            if _is_empty(val):
                continue
            val = _fmt(val)
            parts.append(f"{col}: {val}" if col else val)
        if parts:
            lines.append("; ".join(parts))

    return [
        f"{label}\n" + "\n".join(lines[i : i + rows_per_chunk])
        for i in range(0, len(lines), rows_per_chunk)
    ]


def _detect_header_row(df) -> int:
    """Première ligne (parmi les 12 premières) qui contient au moins la moitié de colonnes remplies."""
    width = df.shape[1]
    for i in range(min(12, len(df))):
        if df.iloc[i].notna().sum() >= max(2, width // 2):
            return i
    return 0


def excel_chunks(path: Path) -> list[tuple[int, str]]:
    import pandas as pd

    result: list[tuple[int, str]] = []
    sheets = pd.read_excel(path, sheet_name=None, header=None)
    for sheet_name, df in sheets.items():
        df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
        if len(df) < 2:
            continue
        h = _detect_header_row(df)
        title_cells = [str(v).strip() for v in df.iloc[:h].values.flatten() if not _is_empty(v)]
        title = " - ".join(title_cells[:2])
        header = [_fmt(v) for v in df.iloc[h].tolist()]
        body = df.iloc[h + 1 : h + 1 + config.MAX_ROWS_PER_TABLE].copy()
        body.columns = header
        label = f"Tableau Excel « {path.name} » feuille « {sheet_name} »" + (f" ({title})" if title else "")
        for chunk in df_to_chunks(body, label):
            result.append((0, chunk))
    return result


def load_csv(path: Path):
    """Lit un CSV (même volumineux). Pour les fichiers ILOSTAT, ne garde que le Maroc."""
    import pandas as pd

    with open(path, "rb") as f:
        first_line = f.readline().decode("utf-8", errors="ignore")
    sep = max([",", ";", "\t"], key=first_line.count)

    for encoding in ("utf-8-sig", "latin-1"):
        try:
            parts, total = [], 0
            for chunk in pd.read_csv(path, sep=sep, encoding=encoding, chunksize=200_000, low_memory=False):
                ref_cols = [c for c in chunk.columns if str(c).lower().startswith("ref_area")]
                for c in ref_cols:
                    mask = chunk[c].astype(str).str.strip().str.upper().isin({"MAR", "MOROCCO", "MAROC"})
                    chunk = chunk[mask]
                if len(chunk):
                    parts.append(chunk)
                    total += len(chunk)
                if total >= config.MAX_ROWS_PER_TABLE:
                    break
            df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            break
        except UnicodeDecodeError:
            continue
    else:
        return None

    # Colonnes peu utiles du format ILOSTAT
    drop = [c for c in df.columns if str(c).lower().startswith(("note", "obs_status", "source"))]
    return df.drop(columns=drop)


def worldbank_chunks(df, path: Path) -> list[tuple[int, str]]:
    """Un seul extrait par indicateur, années récentes en premier (évite de remonter de vieilles années)."""
    out = []
    for (label, code), g in df.groupby(["indicateur", "code"], sort=False):
        g = g.sort_values("annee", ascending=False)
        years = " ; ".join(f"{int(a)} : {_fmt(round(float(v), 2)).replace('.', ',')}" for a, v in zip(g["annee"], g["valeur"]))
        latest = int(g["annee"].max())
        out.append((0, (
            f"[Document : {path.stem}]\nBanque mondiale / OIT (estimations modélisées, qui peuvent différer des chiffres du HCP) "
            f"- Maroc - {label} ({code}). Dernière année disponible : {latest}.\n{years}"
        )))
    return out


def csv_chunks(path: Path) -> list[tuple[int, str]]:
    df = load_csv(path)
    if df is None or df.empty:
        print(f"   [!] {path.name}: aucune ligne exploitable (pour ILOSTAT, il faut des lignes ref_area = MAR).")
        return []
    if {"indicateur", "code", "annee", "valeur"} <= set(df.columns):  # fichiers de download_worldbank.py
        return worldbank_chunks(df, path)
    label = f"Données CSV « {path.name} » (Maroc)"
    return [(0, c) for c in df_to_chunks(df.head(config.MAX_ROWS_PER_TABLE), label)]


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def file_to_chunks(path: Path) -> list[tuple[int, str]]:
    """Retourne une liste [(page, texte_du_chunk)]."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return pdf_chunks(path)
    if ext == ".docx":
        return docx_chunks(path)
    if ext in (".xlsx", ".xls"):
        return excel_chunks(path)
    if ext == ".csv":
        return csv_chunks(path)
    if ext in (".txt", ".md"):
        text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
        return [(0, c) for c in split_text(text)]
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexe les documents dans ChromaDB")
    parser.add_argument("--reset", action="store_true", help="efface la base avant d'indexer")
    parser.add_argument("--only", default="", help="n'indexe que les fichiers dont le chemin contient ce texte (ex. worldbank)")
    args = parser.parse_args()

    import chromadb
    from embeddings import Embedder

    files = sorted(
        p for p in config.RAW_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED and args.only.lower() in p.relative_to(config.RAW_DIR).as_posix().lower()
    )
    if not files:
        print(f"Aucun document trouvé dans {config.RAW_DIR}. Télécharge des PDF/Excel/CSV d'abord.")
        return

    config.DB_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(config.DB_DIR))
    if args.reset:
        try:
            client.delete_collection(config.COLLECTION_NAME)
            print("Base vectorielle réinitialisée.")
        except Exception:
            pass
    collection = client.get_or_create_collection(config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    print(f"Chargement du modèle d'embeddings ({config.EMBEDDING_MODEL})...")
    embedder = Embedder()

    for path in files:
        rel = path.relative_to(config.RAW_DIR).as_posix()
        print(f"\n-> {rel}")
        try:
            chunks = file_to_chunks(path)
        except Exception as exc:
            print(f"   [ERREUR] lecture impossible : {exc}")
            continue
        if not chunks:
            continue

        collection.delete(where={"source": rel})  # remplace l'ancienne version du fichier
        texts = [c[1] for c in chunks]
        vectors = embedder.embed_passages(texts)
        prefix = hashlib.md5(rel.encode()).hexdigest()[:10]
        category = rel.split("/")[0] if "/" in rel else "autre"
        for start in range(0, len(chunks), 500):
            end = start + 500
            collection.add(
                ids=[f"{prefix}-{i}" for i in range(start, min(end, len(chunks)))],
                documents=texts[start:end],
                embeddings=vectors[start:end],
                metadatas=[
                    {"source": rel, "page": chunks[i][0], "category": category}
                    for i in range(start, min(end, len(chunks)))
                ],
            )
        print(f"   {len(chunks)} chunks indexés")

    print(f"\nTerminé. Total dans la base : {collection.count()} chunks.")


if __name__ == "__main__":
    main()