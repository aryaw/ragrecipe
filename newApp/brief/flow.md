# RAG Recipe System Flow

```text
┌──────────────────────────────┐
│        MySQL Database        │
│         (recipes)            │
└──────────────┬───────────────┘
               │
               │ fetch_recipes_batch()
               ▼
┌──────────────────────────────┐
│      ETL Pipeline Runner     │
│  newApp/pipeline/runner.py   │
└──────────────┬───────────────┘
               │
               │ row-by-row transform
               ▼
┌──────────────────────────────┐
│         Data Cleaner         │
│  newApp/pipeline/cleaner.py  │
├──────────────────────────────┤
│ - clean HTML/XSS             │
│ - parse ingredients          │
│ - parse steps                │
│ - normalize text             │
│ - semantic feature extract   │
│ - build semantic_text        │
│ - validate quality           │
└──────────────┬───────────────┘
               │
               │ cleaned recipe docs
               ▼
┌──────────────────────────────┐
│      Embedding Pipeline      │
│ newApp/pipeline/embedder.py  │
├──────────────────────────────┤
│ SentenceTransformer          │
│ Model: BAAI/bge-m3           │
│ normalize embeddings         │
└──────────────┬───────────────┘
               │
               │ vector embedding
               ▼
┌──────────────────────────────┐
│          PGVector            │
│      PostgreSQL + pgvector   │
│      recipe_embeddings       │
└──────────────────────────────┘



========================================================
                ONLINE QUERY PIPELINE
========================================================


┌──────────────────────────────┐
│           Frontend           │
│      web/index.html          │
└──────────────┬───────────────┘
               │
               │ POST /query
               ▼
┌──────────────────────────────┐
│         FastAPI API          │
│      newApp/api/main.py      │
└──────────────┬───────────────┘
               │
               │ generate_recommendations()
               ▼
┌──────────────────────────────┐
│   Recommendation Service     │
│ services/recommendation_     │
│          service.py          │
└──────────────┬───────────────┘
               │
               │ bootstrap query
               ▼
┌──────────────────────────────┐
│       Query Pipeline         │
│ core/pipeline/query_         │
│         pipeline.py          │
└──────────────┬───────────────┘
               │
               ├─────────────────────────────┐
               │                             │
               ▼                             ▼
┌──────────────────────┐      ┌────────────────────────┐
│ Query Parser         │      │ User Context Extractor │
│ parser.py + rules.py │      │ LLM                    │
├──────────────────────┤      ├────────────────────────┤
│ - intent detect      │      │ - allergies            │
│ - constraints        │      │ - preferences          │
│ - meal planning      │      │ - avoid ingredients    │
│ - cook time          │      │ - diet/health          │
└──────────┬───────────┘      └──────────┬─────────────┘
           │                              │
           └──────────────┬───────────────┘
                          │
                          ▼
┌──────────────────────────────┐
│        Query Embedder        │
│ infra/embeddings/embedder.py │
├──────────────────────────────┤
│ build_query_text()           │
│ multilingual expansion       │
│ semantic embedding           │
└──────────────┬───────────────┘
               │
               │ query vector
               ▼
┌──────────────────────────────┐
│      PGVector Retrieval      │
│      infra/db/pg.py          │
├──────────────────────────────┤
│ search_similar()             │
│ vector similarity            │
│ hybrid lexical score         │
│ adaptive top-k               │
└──────────────┬───────────────┘
               │
               │ candidate recipes
               ▼
┌──────────────────────────────┐
│         Retriever            │
│ core/retrieval/retriever.py  │
├──────────────────────────────┤
│ - soft filtering             │
│ - nutrition scoring          │
│ - protein boost              │
│ - cook time scoring          │
│ - preference matching        │
└──────────────┬───────────────┘
               │
               │ retrieved docs
               ▼
┌──────────────────────────────┐
│           Ranker             │
│ core/ranking/ranker.py       │
├──────────────────────────────┤
│ - semantic ranking           │
│ - hard constraint removal    │
│ - allergy filtering          │
│ - gluten filtering           │
│ - LLM reranking              │
└──────────────┬───────────────┘
               │
               │ ranked recipes
               ▼
┌──────────────────────────────┐
│      Constraint Filter       │
│ filter/constraint_filter.py  │
├──────────────────────────────┤
│ - allergy filtering          │
│ - gluten filtering           │
│ - low sugar filtering        │
│ - cook time filtering        │
│ - relaxed fallback stages    │
│ - anti-empty guarantee       │
└──────────────┬───────────────┘
               │
               │ filtered recipes
               ▼
┌──────────────────────────────┐
│        Meal Planner          │
│ core/planner/planner.py      │
├──────────────────────────────┤
│ - meal calendar              │
│ - breakfast/lunch/dinner     │
│ - LLM planning               │
│ - fallback planner           │
└──────────────┬───────────────┘
               │
               │ final response
               ▼
┌──────────────────────────────┐
│        FastAPI Response      │
│     JSON Results + Plan      │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│          Frontend UI         │
│  Recipe Cards / Meal Plan    │
└──────────────────────────────┘
```