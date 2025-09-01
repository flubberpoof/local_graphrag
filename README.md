GraphRAG: Graph-Based Retrieval-Augmented Generation


📌 Overview

GraphRAG is a two-phase Retrieval-Augmented Generation (RAG) system that combines the strengths of knowledge graphs with LLM-based reasoning to answer complex queries over structured and unstructured text data (e.g., SEC 10-K filings, broker reports, research notes).

Unlike traditional RAG pipelines that rely only on semantic similarity search over text chunks, GraphRAG builds an entity-relationship graph and community-level summaries to enable:

High-level reasoning via community summaries (fast & interpretable).

Fine-grained reasoning via entity-level traversal and chunk reranking (precise & evidence-grounded).

Transparent and explainable results with debug logging and retrieval previews.


⚙️ System Architecture

GraphRAG operates in two phases:

Build phase (preprocessing + knowledge graph construction).

Query phase (community retrieval + chunk retrieval).

1. Build Phase

The build phase parses raw documents (e.g., 10-K filings) and builds a Neo4j-based knowledge graph. It consists of two scripts:

build_kg.py

Input: Raw documents (PDFs, TXT, or JSON).

Steps:

Entity Extraction

Uses an LLM to extract Entity nodes (e.g., "SECURITIES AND EXCHANGE COMMISSION", "Derivative Instruments").

Creates RELATION edges between entities (with optional weights for strength).

Links text Chunk nodes via MENTIONS relationships.

Persistence in Neo4j

Entities, relationships, and chunks are inserted into the Neo4j graph database.

Output: Populated Neo4j graph with Entity, Chunk, and Relationship nodes.

build_communities.py

Input: Knowledge graph (Neo4j).

Steps:

Community Detection

Runs graph clustering to group entities into higher-level "Communities" (e.g., Risk Factors, Liquidity, Derivative Instruments).

Community Summarization

Uses an LLM to generate a summary and findings list for each community.

Stores results as Community nodes in Neo4j.

Embeddings & Indexing

Embeds community summaries with a sentence transformer or BGE model.

Creates an entity-to-community map for fast query-time filtering.

Output: Neo4j enriched with Community nodes and summary embeddings.

2. Query Phase

The query phase uses two-stage reasoning:

answer_query.py

This is the main entrypoint for answering user questions.

Inputs:

Query string (from CLI or function call).

Prebuilt Neo4j graph (from Build phase).

Steps:

Phase 1 — Community-Level Retrieval

Embed the query and retrieve the top-k most similar communities.

Pull community summaries + findings from Neo4j.

Generate an initial answer via LLM.

Score the answer for relevance.

If score ≥ threshold → return Phase 1 answer (fast path).

Otherwise, continue to Phase 2.

Phase 2 — Entity- and Chunk-Level Retrieval

Extract top entities from the query.

Traverse the graph (RELATION*0..2) to find related chunks.

Rank chunks by a hybrid score:

Graph-based relationship strength.

Semantic similarity (BGE embeddings).

Enforce token budget:

Retrieve N chunks total.

Prune to fit within max context length.

Log how many chunks were retrieved vs used.

Preview top 10 chunks for transparency.

Pass final context to LLM for detailed, evidence-grounded answer.


🧩 Key Components
Entities

:Entity { name, type, ... }

Extracted from documents (companies, instruments, risks, regulations, etc.).

Chunks

:Chunk { id, text }

Text segments linked to entities (MENTIONS relationships).

Communities

:Community { id, title, summary, findings, rating }

Groups of entities + their aggregated summaries.

Relationships

(:Entity)-[:RELATION { strength }]->(:Entity)

Weighted edges capturing semantic or contextual relationships.


🛠️ Setup & Installation
1. Clone Repo
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

2. Create Virtual Environment
python -m venv .venv
source .venv/bin/activate

3. Install Dependencies
pip install -r requirements.txt

4. Configure Environment

Create a .env file:

NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password


🚀 Usage
Step 1 — Build Knowledge Graph
python src/build_kg.py --input data/10k_reports/

Step 2 — Build Communities
python src/build_communities.py

Step 3 — Run Queries
python src/answer_query.py --query "What risks were mentioned in the 10-K?"


Example output:

========== PHASE 1: Community-level Retrieval ==========
[INFO] Top communities: ['Risk Factors', 'Liquidity & Debt']
[INFO] Phase 1 relevance score: 0.92
✅ Returning Phase 1 answer.

=== Final Answer ===
The 10-K highlights risks related to derivative instruments, debt management, and acquisitions/divestitures.


If Phase 2 is triggered:

========== PHASE 2: Entity-level Reasoning ==========
[INFO] Anchor entities: ['SECURITIES AND EXCHANGE COMMISSION', 'DERIVATIVE INSTRUMENTS']
[INFO] Retrieved 125 chunks, using top 30 after pruning.
[INFO] Preview of top 10 chunks:
- "Risk Factors: Derivative Instruments expose the company to ..."
- "Debt obligations could materially affect liquidity ..."
...
=== Final Answer ===
The filing identifies risks related to derivative exposure, liquidity constraints, and significant debt obligations.

📊 Debugging & Logging

GraphRAG includes extensive logging for transparency:

[DEBUG] Top communities by similarity — community retrieval.

[DEBUG] Anchor entities — query-to-entity mapping.

[INFO] Retrieved X chunks, using Y after pruning — chunk usage.

[INFO] Preview of top 10 chunks — sample context passed to the LLM.

This ensures explainability for end-users and developers.


🔍 Why GraphRAG?

Traditional RAG (vector search only) struggles with:

Large documents with weak semantic signals.

Overlapping contexts (e.g., multiple sections mentioning "risks").

Explainability (hard to know why a chunk was retrieved).

GraphRAG improves on this by:

Community summarization → fast, interpretable high-level answers.

Entity-level traversal → captures context-rich relationships.

Hybrid scoring (graph + embeddings) → balances structure + semantics.

Explainable retrieval logs → users can inspect context chunks.


📚 References

Microsoft Research — GraphRAG paper

Neo4j Graph Data Science Library

SentenceTransformers / BGE Embeddings


📝 License

MIT License — free to use, modify, and distribute.