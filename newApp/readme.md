# RAG Recipe AI System (Updated Architecture)

## Overview

Sistem ini adalah **RAG (Retrieval-Augmented Generation) berbasis AI** untuk pencarian resep makanan yang:

- Context-aware (memahami maksud user)
- Constraint-aware (diet, alergi, preferensi)
- Robust terhadap data kotor (noise, duplikasi, embedding rusak)
- Multi-language ready (ID, EN, FR, ES, dll)

Sistem menggunakan kombinasi:

- Semantic Retrieval (embedding + vector DB)
- Dynamic Filtering (rule + soft constraint scoring)
- LLM Reasoning (opsional, bukan core dependency)
- Anti-empty pipeline (tidak pernah return kosong)

---

## Tujuan Sistem

- Menghasilkan hasil yang **relevan secara semantik dan konteks**
- Menghindari over-filtering (hasil kosong)
- Menghindari data junk masuk ke pipeline
- Mendukung query kompleks (multi constraint)
- Production ready (robust + scalable)

---

## Arsitektur Sistem (Updated)

User Query  
↓  
Parser (rule + normalization + multilingual expansion)  
↓  
Embedding (BGE-M3 / CPU fallback safe)  
↓  
Vector Search (PostgreSQL pgvector)  
↓  
Retriever (hybrid: semantic + lexical + adaptive limit)  
↓  
Soft Constraint Filter (dynamic, user-aware)  
↓  
Ranker (hybrid scoring: similarity + lexical + signals)  
↓  
Validator (violation scoring, anti over-filter)  
↓  
Planner (optional, LLM / rule fallback)  
↓  
Output (Recipes / Meal Plan)

---

## Core Improvement dari Versi Lama

- Tidak bergantung penuh ke LLM
- Tidak ada “if-else hell”
- Dynamic constraint system
- Anti-empty guarantee
- Deduplication di semua layer
- Embedding validation (zero-vector guard)
- Multilingual semantic expansion

---

## Teknologi yang Digunakan

### Embedding
- BAAI/bge-m3
- Dim: 1024
- CPU-safe fallback
- Normalize enabled

### Database
- PostgreSQL + pgvector (retrieval)
- MySQL (source ETL)

### Backend
- FastAPI

### LLM
- Optional (tidak critical path)
- Local: mistral / llama-cpp
- Prod: OpenAI (gpt-4o-mini)

---

## Pipeline Detail

### 1. Parser

Output:
- intent
- diet
- forbidden_ingredients
- avoid_ingredients
- prefer_ingredients
- max_cook_time
- flags (high_protein, gluten_free, dll)

Fitur:
- multilingual expansion
- synonym mapping
- normalization

---

### 2. Embedding

- Query → vector
- CPU fallback jika GPU error
- Auto-skip jika embedding invalid

---

### 3. Retrieval (PGVector)

- Adaptive candidate size (top_k * multiplier)
- Hybrid scoring:
  - semantic similarity
  - lexical match

Query:
- ORDER BY embedding distance
- optional lexical scoring

---

### 4. Soft Filtering (NO HARD CUT)

Filtering bersifat:
- probabilistic
- relaxed

Contoh:
- cook_time boleh 1.5x dari constraint
- protein threshold flexible
- forbidden → strong penalty, bukan langsung drop

---

### 5. Ranking

Score:
```
score = similarity * weight + lexical * weight + signals
```

Signals:
- ingredient match
- preference match
- penalty avoidance

---

### 6. Validator (ANTI OVER-FILTER)

- violation scoring
- hard constraint → penalty tinggi
- soft constraint → penalty kecil

Output strategy:
- strong match (< threshold)
- relaxed match (< higher threshold)
- fallback → top results

---

### 7. Planner

Opsional:
- LLM planner
- Rule-based fallback

Fungsi:
- generate meal plan
- avoid duplicate
- maintain variety

---

## Data Quality Layer (WAJIB)

### Cleaner
- remove HTML/XSS
- normalize text
- remove noise & units

### Validator
- minimal semantic length
- drop junk (test, angka, dll)

### Deduplication
- fingerprint (title + ingredients)
- skip duplicate sebelum insert

---

## Embedding Safety

- skip jika:
  - vector kosong
  - dim tidak sesuai
  - >98% zero

---

## Dynamic Filtering System

Tidak pakai:
```
if vegan:
   ...
```

Diganti dengan:
- scoring system
- multilingual matching
- semantic expansion

---

## Anti-Empty Guarantee

Pipeline memastikan:
- jika hasil kosong → fallback
- jika over-filter → relax constraint
- minimal result selalu ada

---

## Logging & Metrics

- mysql_fetch (input/output rows)
- pg_search (returned, limit)
- embedding_metrics (error / skip)
- api_metrics (latency, result_count)

---

## Mode Environment

DEV:
- CPU embedding
- local LLM

PROD:
- optimized embedding
- optional LLM

---

## Struktur Project

newApp/
 ├── core/
 │    ├── parser/
 │    ├── retrieval/
 │    ├── ranking/
 │    ├── pipeline/
 │    └── filter/
 ├── infra/
 │    ├── db/
 │    └── embeddings/
 ├── services/
 ├── utils/
 ├── api/
 └── scripts/

---

## Kesimpulan

✔ Hybrid RAG modern  
✔ Tidak bergantung penuh ke LLM  
✔ Dynamic constraint system  
✔ Anti-empty pipeline  
✔ Production ready  
✔ Multi-language aware  

---

## Penjelasan Non-Teknis

1. User tanya resep
2. Sistem cari banyak kandidat
3. Sistem filter dengan aturan fleksibel
4. Sistem ranking yang paling cocok
5. Sistem pastikan tidak kosong
6. (Opsional) buat meal plan

Hasil:
- Lebih relevan
- Lebih aman
- Lebih stabil