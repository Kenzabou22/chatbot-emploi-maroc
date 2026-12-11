# Intelligent Chatbot for Analyzing Unemployment and Employment in Morocco

A RAG (Retrieval-Augmented Generation) chatbot that answers questions about unemployment and employment in Morocco in **French, Arabic and English**. It answers only from official documents stored on disk (HCP, World Bank, ILO) and shows the sources of every answer, so each figure can be checked.

- **Backend**: Python, FastAPI, LangChain, ChromaDB, local multilingual embeddings, Gemini (free API)
- **Mobile app**: Flutter (runs on Android, iOS and in a browser)
- **Evaluation**: 25 test questions with expected figures, plus RAGAS (LLM-as-judge)

## Architecture

```
Documents on disk (Word, PDF, CSV)                       data/raw/
        |  ingest.py : extraction, table cleaning, chunking (220 words)
        v
Embeddings (intfloat/multilingual-e5-base, local)  ->  ChromaDB      data/chroma_db/

Flutter app  ->  FastAPI (POST /chat)  ->  LangChain
                                             1. PeriodAwareRetriever (top 6 passages, detects "Q3 2026")
                                             2. ChatPromptTemplate (strict rules + passages + question)
                                             3. Gemini (ChatGoogleGenerativeAI)
             <-  answer + sources  <---------
```

| Component | Technology |
|---|---|
| RAG framework | LangChain (`BaseRetriever`, `ChatPromptTemplate`, LCEL chain, `langchain-chroma`) |
| Vector database | ChromaDB (persistent, cosine distance) |
| Embeddings | `intfloat/multilingual-e5-base` via sentence-transformers (local, free) |
| LLM | Google Gemini (`gemini-3.5-flash-lite`, free tier) |
| API | FastAPI + Uvicorn |
| Mobile app | Flutter (`http`, `shared_preferences`) |
| Evaluation | RAGAS, custom keyword tests |

## Key features

- **Table cleaning**: HCP tables (two-level headers, merged cells) are rewritten as complete sentences, so each number keeps its period, group and area. 2026 PDF tables are rebuilt from word positions.
- **Period-aware retrieval**: a question about "Q3 2026" reserves retrieval slots for that quarter's documents, which avoids mixing quarters.
- **Survey break warning**: until 2025 the HCP published the ENE survey; from 2026 it publishes the EMO (strict unemployment). The two series are not comparable and the chatbot says so.
- **No invention**: if the information is not in the documents (for example a forecast for 2030), the chatbot says so.
- **Sources**: every answer lists the file, page and extract used.
- **Multilingual**: questions in French, Arabic (right-to-left display) and English.

## Project structure

```
backend/
  api.py                 FastAPI application (/health, /chat)
  rag.py                 RAG engine built with LangChain
  ingest.py              document extraction, cleaning, chunking, indexing
  embeddings.py          local embedding model
  config.py              settings (paths, models, chunk size)
  download_worldbank.py  downloads 9 World Bank / ILO indicators for Morocco
  audit_data.py          checks that every file is read correctly
  chat_cli.py            test in the terminal
  evaluate.py            25 questions with expected keywords
  questions_test.json    test questions
  evaluate_ragas.py      RAGAS evaluation
  ragas_questions.json   12 questions with reference answers
mobile/                  Flutter application (lib/main.dart)
data/raw/                source documents (HCP, World Bank, reports)
```

## Data

| Source | Content |
|---|---|
| HCP (Haut-Commissariat au Plan) | Employment notes: annual 2022-2025, quarterly Q1-Q3 2024, 2025 and 2026 |
| Survey quality report | National Employment Survey 2024 (methodology) |
| World Bank / ILO | 9 indicators: unemployment (total, male, female, youth, advanced education), labor force participation, employment ratio, labor force, GDP growth |

## Installation

Requirements: Python 3.10+, Flutter SDK, a free Gemini API key from https://aistudio.google.com/apikey

```bash
cd backend
python -m venv venv
venv\Scripts\activate            # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt

copy .env.example .env           # Linux/Mac: cp .env.example .env
```
Open `backend/.env` and put your key in `GEMINI_API_KEY`. The `.env` file is ignored by Git and is never published.

## Usage

**1. Build the vector database** (the first run downloads the embedding model, about 1 GB):
```bash
python download_worldbank.py     # optional: refresh the World Bank files
python ingest.py
```

**2. Test in the terminal:**
```bash
python chat_cli.py
```

**3. Start the API:**
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```
Interactive documentation: http://localhost:8000/docs

**4. Start the mobile app** (second terminal):
```bash
cd mobile
flutter pub get
flutter run -d chrome            # or an Android emulator: flutter run
```
In the app, the settings icon sets the server address: `http://localhost:8000` in Chrome, `http://10.0.2.2:8000` on the Android emulator, `http://<PC-IP>:8000` on a real phone (same Wi-Fi). On Android, the app needs the `INTERNET` permission and `android:usesCleartextTraffic="true"` in `AndroidManifest.xml` while the server uses plain HTTP.

## Evaluation

**1. Test questions** (`python evaluate.py`): 25 questions covering precise HCP figures, period comparisons, the ENE/EMO survey break, World Bank data, Arabic and English questions, and trap questions (France, 2030, a missing quarter). First run: **16 of 17** keyword-checked questions correct (94 %). The one failure, an English question using "Q3", was fixed by recognizing "Q" quarters and translating English and Arabic keywords for the search. All five trap questions were answered with "not in the documents".

**2. RAGAS** (`python evaluate_ragas.py`): 12 questions with reference answers, Gemini as the judge.

| Metric | Score | Meaning |
|---|---|---|
| faithfulness | 1.00 | answers are fully supported by the retrieved passages |
| answer relevancy | 0.83 | answers address the question |
| context precision | 0.68 | useful passages are not always ranked first |
| context recall | 0.92 | retrieved passages contain almost all the needed information |

The judge is a free-tier LLM, so scores are indicative and can vary slightly between runs.

## Limitations and future work

- The free Gemini model sometimes adds a secondary World Bank figure to an HCP answer; it is labelled as a modelled estimate.
- Very broad questions ("compare 2025 and 2026") can retrieve methodology pages instead of figures; precise questions work best.
- Context precision (0.68) can be improved with a re-ranking step.
- Data stops at Q3 2026; new HCP releases must be added to `data/raw/` and indexed with `python ingest.py`.
- The free API quota limits the number of questions per minute.
- Future work: automatic ingestion of new releases, charts in the app, deployment of the API on a server.

## Author

Prénom Nom, student project, 2026.