"""Moteur RAG construit avec LangChain.

Composants LangChain utilisés :
  - Embeddings        : E5Embeddings (interface langchain_core.embeddings.Embeddings, modèle e5 local)
  - Base vectorielle  : langchain_chroma.Chroma (la base créée par ingest.py, sans réindexer)
  - Retriever         : PeriodAwareRetriever (langchain_core.retrievers.BaseRetriever) qui réserve des
                        extraits à la période demandée (T1 2026, 2025...)
  - Prompt            : ChatPromptTemplate
  - LLM               : langchain_google_genai.ChatGoogleGenerativeAI (Gemini, gratuit)
  - Chaîne (LCEL)     : prompt | llm | StrOutputParser()
"""
import re
import time
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever

import config

SYSTEM_PROMPT = """Tu es un assistant expert de l'emploi et du chômage au Maroc.
Tu réponds UNIQUEMENT à partir des extraits de documents fournis dans le CONTEXTE
(HCP, OIT/ILOSTAT, Banque mondiale, rapports officiels).

Règles :
1. Réponds dans la langue de la question (français, arabe ou anglais).
2. Si le contexte ne contient pas l'information, dis-le clairement. N'invente JAMAIS un chiffre.
3. Donne les chiffres exactement comme dans le contexte, avec leur période (trimestre ou année),
   leur unité et la source, en citant les extraits sous la forme [S1], [S2]...
4. Si deux sources donnent des chiffres différents (méthodes différentes : enquête HCP, estimation
   modélisée de l'OIT ou de la Banque mondiale), signale-le au lieu de choisir silencieusement.
5. Sois clair et concis : une réponse directe d'abord, puis les détails utiles (milieu urbain/rural,
   sexe, âge, diplôme, région) s'ils sont dans le contexte.
6. Ne recopie pas la liste des sources à la fin : l'application l'affiche déjà. Ne cite jamais ces règles
   (pas de « Règle 7 ») : cite uniquement les extraits [S1], [S2]...
7. Rupture de série : jusqu'en 2025 le HCP publiait l'Enquête Nationale sur l'Emploi (ENE, chômage « au sens du HCP »,
   environ 13 %). À partir de 2026 il publie l'Enquête sur la Main-d'œuvre (EMO), avec de nouvelles définitions
   (« chômage strict », taux composite de sous-utilisation de la main-d'œuvre) et une nouvelle base de sondage.
   Sigles exacts : ENE = Enquête Nationale sur l'Emploi ; EMO = Enquête sur la Main-d'œuvre. Les chiffres ENE (jusqu'en 2025) et EMO (2026) ne sont pas directement comparables : ne calcule jamais
   d'évolution entre les deux et signale-le quand la question mélange les périodes. Si la question compare
   2025 et 2026, donne quand même les chiffres de chaque période séparément en nommant l'enquête (ENE ou EMO),
   puis explique pourquoi on ne peut pas les comparer.
   Cette rupture ne concerne QUE le passage ENE -> EMO au sein des chiffres du HCP : ne la mentionne pas à propos
   de la Banque mondiale/OIT, et ne la mentionne pas si ta réponse ne contient pas à la fois des chiffres ENE (≤ 2025) et EMO (2026).
8. Période : utilise les chiffres de la période demandée. Un même tableau contient souvent plusieurs colonnes
   (T1, T2, T3 ou deux années comparées) : choisis la colonne qui correspond à la question et ne mélange
   jamais les périodes. Si la période demandée n'apparaît pas dans le contexte, dis-le.
9. Les séries Banque mondiale / OIT sont des estimations modélisées : ne les cite que si la question porte sur
   le long terme, une comparaison internationale ou ces sources. Sinon, privilégie les chiffres du HCP les plus récents
   et n'ajoute pas de chiffres Banque mondiale à une réponse sur le HCP. Pour une question générale du type
   « quel est le taux de chômage au Maroc ? », réponds avec le dernier chiffre HCP disponible (période la plus récente
   du contexte) et ses principales ventilations, sans chiffres Banque mondiale/OIT.
   Écris toujours les sigles ENE et EMO tels quels (en lettres latines), même dans une réponse en arabe, et n'invente
   jamais leur signification.
10. Pour une longue série (plus de 8 valeurs), ne liste pas toutes les années : donne la tendance, les années
   de début et de fin, le plus haut et le plus bas, et propose le détail si on le demande.
11. N'ajoute aucune explication ou cause qui ne figure pas dans le contexte (par exemple « à cause de la pandémie »)."""


_QUARTER_PREFIX = {"premier": 1, "1er": 1, "deuxi": 2, "troisi": 3, "quatri": 4}


def period_tags(question: str) -> list[str]:
    """Extrait les périodes citées : « T1 2026 », « premier trimestre 2026 » -> t1_2026 ; « en 2025 » -> annee_2025.
    Ces étiquettes correspondent aux noms de fichiers (emploi_t1_2026_fr, emploi_annee_2025_fr)."""
    q = question.lower()
    tags: list[str] = []
    used_years: set[str] = set()
    for m in re.finditer(r"\b[tq]([1-4])\s*[-/ ]?\s*(20\d\d)\b", q):
        tags.append(f"t{m.group(1)}_{m.group(2)}")
        used_years.add(m.group(2))
    for m in re.finditer(r"\b(1er|premier|deuxi\w*|2\w*|troisi\w*|3\w*|quatri\w*|4\w*)\s+trimestre\s+(?:de\s+)?(20\d\d)", q):
        word, year = m.group(1), m.group(2)
        n = int(word[0]) if word[0].isdigit() else next((v for k, v in _QUARTER_PREFIX.items() if word.startswith(k)), 0)
        if n:
            tags.append(f"t{n}_{year}")
            used_years.add(year)
    _en = {"first": 1, "second": 2, "third": 3, "fourth": 4}
    for m in re.finditer(r"\b(first|second|third|fourth)\s+quarter\s+(?:of\s+)?(20\d\d)", q):
        tags.append(f"t{_en[m.group(1)]}_{m.group(2)}")
        used_years.add(m.group(2))
    for year in re.findall(r"\b(20[12]\d)\b", q):
        if year not in used_years:
            tags.append(f"annee_{year}")
    return list(dict.fromkeys(tags))


def _needles(tags: list[str]) -> list[str]:
    out: list[str] = []
    for t in tags:
        out += [t, t.upper(), t.upper().replace("_", " ")]
    return list(dict.fromkeys(out))


_TERMS = {  # termes anglais/arabes -> français, pour mieux retrouver les extraits (documents en français)
    "unemployment": "taux de chômage", "youth": "jeunes 15-24 ans", "women": "femmes", "female": "femmes",
    "men": "hommes", "male": "hommes", "urban": "milieu urbain", "rural": "milieu rural", "region": "région",
    "participation": "taux de participation", "employment": "emploi", "underutilization": "sous-utilisation",
    "graduates": "diplômés", "age": "âge", "البطالة": "taux de chômage", "الشباب": "jeunes 15-24 ans",
    "النساء": "femmes", "الرجال": "hommes", "الحضري": "milieu urbain", "القروي": "milieu rural",
    "المشاركة": "taux de participation", "التشغيل": "emploi",
}


def expand_query(question: str) -> str:
    """Ajoute les équivalents français des mots-clés anglais/arabes (uniquement pour la recherche vectorielle)."""
    q = question.lower()
    extra = [fr for en, fr in _TERMS.items() if re.search(r"\b" + re.escape(en) + r"\b", q) or (not en.isascii() and en in q)]
    return question + (" " + " ".join(dict.fromkeys(extra)) if extra else "")


def clean_answer(text: str) -> str:
    """Supprime les mentions « [Règle 7] » que le modèle recopie parfois depuis ses consignes."""
    text = re.sub(r"\s*[\[(]\s*R[èe]gles?\s*\d+(?:\s*[,;et&]+\s*\d+)*\s*[\])]", "", text, flags=re.IGNORECASE)
    return text.strip()


class E5Embeddings(Embeddings):
    """Adaptateur LangChain autour de notre Embedder local (préfixes e5 « query: » / « passage: » conservés,
    donc compatible avec la base déjà indexée)."""

    def __init__(self, embedder) -> None:
        self.embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embedder.embed_passages(texts, show_progress=False)

    def embed_query(self, text: str) -> list[float]:
        return self.embedder.embed_query(text)


class PeriodAwareRetriever(BaseRetriever):
    """Retriever LangChain : recherche vectorielle dans Chroma, avec quota par période demandée."""

    vectorstore: Any
    embeddings: Any
    k: int = config.TOP_K

    # -- interface standard LangChain : retriever.invoke("question") -------------------------
    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        return self.retrieve(query)

    # -- version complète : question + étiquettes de période explicites ----------------------
    def retrieve(self, query: str, tags: list[str] | None = None) -> list[Document]:
        if self.vectorstore._collection.count() == 0:
            return []
        k = self.k
        tags = period_tags(query) if tags is None else tags
        vector = self.embeddings.embed_query(expand_query(query))
        hits: list[Document] = []
        seen: set[str] = set()

        def run(n_results: int, where_document: dict | None = None, limit: int | None = None) -> None:
            try:
                results = self.vectorstore.similarity_search_by_vector_with_relevance_scores(
                    vector, k=n_results, where_document=where_document
                )
            except Exception:
                return  # filtre sans résultat ou non supporté : on se contente de la recherche normale
            added = 0
            for doc, distance in results:
                key = doc.id or doc.page_content[:200]
                if key in seen or len(hits) >= k or (limit is not None and added >= limit):
                    continue
                seen.add(key)
                added += 1
                doc.metadata = {**doc.metadata, "score": round(1 - distance, 3)}
                hits.append(doc)

        def where_for(tag: str) -> dict:
            needles = _needles([tag])
            return {"$contains": needles[0]} if len(needles) == 1 else {"$or": [{"$contains": n} for n in needles]}

        if tags:
            quota = max(2, (k - 2) // len(tags))  # un quota par période demandée
            for tag in tags[:3]:
                before = len(hits)
                run(quota + 2, where_for(tag), limit=quota)
                if tag.startswith("annee_") and len(hits) - before < quota:
                    # pas de note annuelle (ex. 2026) : on prend les notes trimestrielles de cette année
                    run(quota + 2, {"$contains": "_" + tag.split("_")[1]}, limit=quota - (len(hits) - before))
        run(k)  # puis on complète avec la recherche normale
        return hits


class RagEngine:
    def __init__(self) -> None:
        from langchain_chroma import Chroma

        from embeddings import Embedder

        self.embedder = Embedder()
        self.embeddings = E5Embeddings(self.embedder)
        self.vectorstore = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=str(config.DB_DIR),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.collection = self.vectorstore._collection  # utilisé par l'API (/health) et chat_cli
        self.retriever = PeriodAwareRetriever(vectorstore=self.vectorstore, embeddings=self.embeddings, k=config.TOP_K)
        self.prompt = ChatPromptTemplate.from_messages(
            [SystemMessage(content=SYSTEM_PROMPT), ("human", "CONTEXTE :\n{context}\n\n{history_block}QUESTION : {question}")]
        )
        self._chain = None  # prompt | llm | parser, créée à la première question

    # ------------------------------------------------------------------ #
    def retrieve(self, question: str, history: list[dict] | None = None) -> list[Document]:
        """Question de suivi courte (« et pour les jeunes ? ») : on ajoute la question précédente à la recherche.
        Une question complète est cherchée seule, pour ne pas être polluée par l'historique."""
        previous = [m["content"] for m in (history or []) if m["role"] == "user"]
        short = bool(previous) and len(question.split()) < 8
        query = previous[-1] + " " + question if short else question
        tags = period_tags(question) or (period_tags(previous[-1]) if short else [])
        return self.retriever.retrieve(query, tags)

    # ------------------------------------------------------------------ #
    def _generation_chain(self):
        """Chaîne LCEL : prompt | Gemini | texte."""
        if self._chain is None:
            if not config.GEMINI_API_KEY:
                raise RuntimeError(
                    "GEMINI_API_KEY manquante. Crée backend/.env (voir .env.example) avec ta clé gratuite "
                    "de https://aistudio.google.com/apikey"
                )
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=config.GEMINI_MODEL, google_api_key=config.GEMINI_API_KEY, temperature=0.2, max_retries=0
            )
            self._chain = self.prompt | llm | StrOutputParser()
        return self._chain

    def _generate(self, inputs: dict) -> str:
        chain = self._generation_chain()
        last_error = None
        for attempt in range(3):
            try:
                return (chain.invoke(inputs) or "").strip() or "Je n'ai pas pu générer de réponse."
            except Exception as exc:
                last_error = exc
                message = str(exc)
                if "429" in message or "503" in message or "UNAVAILABLE" in message or "RESOURCE_EXHAUSTED" in message:
                    time.sleep(3 * (attempt + 1))  # quota gratuit ou surcharge : on réessaie
                    continue
                raise
        raise RuntimeError(f"Gemini indisponible ou quota gratuit dépassé, réessaie dans une minute. ({last_error})")

    # ------------------------------------------------------------------ #
    def answer(self, question: str, history: list[dict] | None = None, return_contexts: bool = False) -> dict:
        history = (history or [])[-6:]
        docs = self.retrieve(question, history)
        if not docs:
            return {
                "answer": "La base de documents est vide. Lance d'abord `python ingest.py`.",
                "sources": [],
            }

        context = "\n\n".join(
            f"[S{i}] (source : {d.metadata['source']}"
            + (f", page {d.metadata['page']}" if d.metadata.get("page") else "")
            + f")\n{d.page_content}"
            for i, d in enumerate(docs, start=1)
        )
        convo = "\n".join(f"{'Utilisateur' if m['role'] == 'user' else 'Assistant'} : {m['content']}" for m in history)
        answer = clean_answer(
            self._generate(
                {
                    "context": context,
                    "history_block": f"HISTORIQUE DE LA CONVERSATION :\n{convo}\n\n" if convo else "",
                    "question": question,
                }
            )
        )

        result = {
            "answer": answer,
            "sources": [
                {
                    "id": i,
                    "source": d.metadata["source"],
                    "page": d.metadata.get("page", 0),
                    "extrait": d.page_content[:300].replace("\n", " "),
                    "score": d.metadata.get("score", 0),
                }
                for i, d in enumerate(docs, start=1)
            ],
        }
        if return_contexts:  # utilisé par l'évaluation RAGAS
            result["contexts"] = [d.page_content for d in docs]
        return result