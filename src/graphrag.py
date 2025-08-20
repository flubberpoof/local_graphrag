from pathlib import Path
import re
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Set
import json
import networkx as nx
from collections import defaultdict
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
import community as community_louvain
from src.llm_utils import call_llm_with_retries, safe_json



class GraphRAG:
    def __init__(self, uri: str, user: str, password: str, llm):
        """
        Initializes Neo4j driver, embedding model, and external LLM.
        """
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

        # Using BGE for embeddings
        self.embed_model = SentenceTransformer("BAAI/bge-large-en-v1.5")

        self.llm = llm

        self.entity_embeddings = self._load_entity_embeddings()
        self.community_embeddings = {}
        self.community_dict = {}
        self.entity_to_community = {}

    def close(self):
        self.driver.close()

    def _run(self, query: str, params: dict = None):
        """
        Allows us to run cypher queries.
        """
        with self.driver.session() as session:
            result = session.run(query, params or {})
            return result.data()

    def create_schema(self):
        """
        Create uniqueness constraints on the graph schema.
        """
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE"
        ]
        for c in constraints:
            self._run(c)

    def add_documents_and_chunks(self, docs: Dict[str, List[str]]) -> Dict[str, str]:
        """
        For each document and its chunks:
        - Create Document node
        - Create Chunk nodes with embeddings
        - Link Chunks to Document

        Returns a dictionary mapping chunk_id to chunk_text.
        """
        chunk_texts = {}
        for doc_path, chunks in docs.items():
            doc_id = Path(doc_path).stem
            self._run("MERGE (d:Document {id: $id})", {"id": doc_id})

            for idx, chunk_text in enumerate(chunks):
                chunk_id = f"{doc_id}_chunk_{idx}"
                chunk_texts[chunk_id] = chunk_text
                embedding = None

                self._run(
                    """
                    MERGE (c:Chunk {id: $chunk_id})
                    SET c.text = $text
                    WITH c
                    MATCH (d:Document {id: $doc_id})
                    MERGE (d)-[:HAS_CHUNK]->(c)
                    """,
                    {
                        "chunk_id": chunk_id,
                        "text": chunk_text,
                        "doc_id": doc_id
                    }
                )

        return chunk_texts


    def link_entities_to_chunks(self, entities: Dict[str, List[Tuple[str, str, str]]], chunk_texts: Dict[str, str]) -> None:
        """
        For each Chunk:
        - Create Entity nodes with name and label
        - Embed the surrounding chunk and assign to entity
        - Create MENTIONS relationship from Chunk to Entity
        """
        for chunk_id, ents in entities.items():
            if chunk_id not in chunk_texts:
                continue

            for ent_name, ent_type, ent_desc in ents:
                embedding_input = ent_name
                emb = self.embed_model.encode(embedding_input, convert_to_numpy=True).tolist()

                self._run(
                    """
                    MERGE (e:Entity {name: $name})
                    SET e.label = $label, e.embedding = $embedding
                    WITH e
                    MATCH (c:Chunk {id: $chunk_id})
                    MERGE (c)-[:MENTIONS]->(e)
                    """,
                    {
                        "name": ent_name,
                        "label": ent_type,
                        "embedding": emb,
                        "chunk_id": chunk_id
                    }
                )

    def _load_entity_embeddings(self):
        """
        Load all entity embeddings from the Neo4j graph into a local in-memory dictionary.
        Needed since we are storing embeddings directly on Neo4j nodes and don’t have a dedicated vector DB yet.
        """
        result = self._run("MATCH (e:Entity) RETURN e.name AS name, e.embedding AS embedding")

        return {
            row["name"]: np.array(row["embedding"])
            for row in result if row.get("embedding")
        }

    def _clean_strength(self, val):
        """
        Try to parse a numeric strength value from possibly malformed input.
        Returns float or None.
        """
        if val is None:
            return None

        val = str(val).strip()
        val = val.replace("(", "").replace(")", "").replace("%", "")

        match = re.search(r"\d+(\.\d+)?", val)
        if match:
            try:
                return float(match.group())
            except ValueError:
                pass

        print(f"Warning: could not parse strength from value: {val}")
        return None

    def add_entity_relationships(self, relationships: List[dict]) -> None:
        """
        Create directed relationships between Entity nodes with metadata.
        """
        for rel in relationships:
            self._run(
                """
                MERGE (s:Entity {name: $source})
                MERGE (t:Entity {name: $target})
                MERGE (s)-[r:RELATION {id: $id}]->(t)
                SET r.description = $description, r.strength = $strength
                """,
                {
                    "id": rel["id"],
                    "source": rel["source"],
                    "target": rel["target"],
                    "description": rel.get("description"),
                    "strength": self._clean_strength(rel.get("strength"))
                }
            )

        

    def detect_communities(self) -> Dict[int, List[str]]:
        """
        Detects communities in the graph using Louvain algorithm on the Entity-Entity co-occurrence graph.
        """
        result = self._run(
            """
            MATCH (e1:Entity)-[r:RELATION]-(e2:Entity)
            RETURN e1.name AS source, e2.name AS target, r.strength AS weight
            """
        )

        G = nx.Graph()
        skipped = 0
        for row in result:
            source = row["source"]
            target = row["target"]
            row_weight = row.get("weight")

            try:
                weight = int(row_weight)
            except Exception as e:
                print(f"Skipping ({source}, {target}) - error parsing weight {row_weight}: {e}")
                skipped += 1
                continue

            G.add_edge(source, target, weight=weight)

        partition = community_louvain.best_partition(G, weight="weight", resolution=1.4)

        community_dict = defaultdict(list)
        for entity, comm_id in partition.items():
            community_dict[comm_id].append(entity)

        self.community_dict = dict(community_dict)
        self.entity_to_community = dict(partition)

        sorted_communities = sorted(self.community_dict.items(), key=lambda x: len(x[1]), reverse=True)
        for comm_id, members in sorted_communities:
            print(f"Community {comm_id}: {len(members)} nodes")

        with self.driver.session() as session:
            for name, cid in partition.items():
                session.run(
                    "MATCH (e:Entity {name: $name}) SET e.community_id = $cid",
                    {"name": name, "cid": cid}
                )

        print(f"✅ Community detection complete: {len(partition)} entities grouped into "
              f"{len(self.community_dict)} communities using Louvain.")
        return partition


    def create_communities_and_links(self) -> None:
        """
        Creates community nodes and links all entities to their respective communities
        using the results from detect_communities().
        """
        if not self.community_dict or not self.entity_to_community:
            print("⚠️ No communities detected yet. Run detect_communities() first.")
            return
    
        # Step 1: create unique community nodes
        for community_id in self.community_dict.keys():
            self._run(
                """
                MERGE (c:Community {id: $community_id})
                """,
                {"community_id": community_id}
            )
    
        # Step 2: link entities to their communities
        for entity, community_id in self.entity_to_community.items():
            self._run(
                """
                MATCH (e:Entity {name: $entity_name})
                MATCH (c:Community {id: $community_id})
                MERGE (e)-[:BELONGS_TO]->(c)
                """,
                {"entity_name": entity, "community_id": community_id}
            )
    
        print(f"✅ Created {len(self.community_dict)} Community nodes "
              f"and linked {len(self.entity_to_community)} entities to them.")


    def summarize_communities(self, max_report_length: int = 4000) -> Dict[int, str]:
        """
        Summarize each detected community using the community summary prompt 
        from the prompts folder and an LLM.
        """
    
        summaries = {}
    
        # Use the new community_dict created from Louvain partitioning
        community_dict = self.community_dict  # {community_id -> [entities]}
    
        for comm_id, entity_names in community_dict.items():
            try:
                # --- Step 1: Fetch entities ---
                entities_res = self._run(
                    """
                    MATCH (e:Entity)
                    WHERE e.name IN $entity_names
                    RETURN e.name AS name, e.description AS description, elementId(e) AS id
                    """,
                    {"entity_names": entity_names}
                )
    
                # --- Step 2: Fetch relationships ---
                relationships_res = self._run(
                    """
                    MATCH (a:Entity)-[r:RELATION]-(b:Entity)
                    WHERE a.name IN $entity_names AND b.name IN $entity_names
                    RETURN elementId(r) AS id, a.name AS source, b.name AS target, r.description AS description
                    """,
                    {"entity_names": entity_names}
                )
    
                if not entities_res or not relationships_res:
                    print(f"⚠️ Community {comm_id} skipped — no entity/relationship data.")
                    continue
    
                # --- Step 3: Build input text ---
                entity_lines = [
                    f"{e['id']}|{e['name']}|{e.get('description','No description')}"
                    for e in entities_res
                ]
                rel_lines = [
                    f"{r['id']}|{r['source']}->{r['target']}|{r.get('description','No description')}"
                    for r in relationships_res
                ]
                input_text = "Entities:\n" + "\n".join(entity_lines) + "\n\nRelationships:\n" + "\n".join(rel_lines)
    
                # --- Step 4: Load summarization prompt from file ---
                with open("prompts/community_summary.txt", "r") as f:
                    prompt_template = f.read()
    
                # Fill in template
                prompt = prompt_template.replace("{input_text}", input_text).replace("{max_report_length}", str(max_report_length))
    
                # --- Step 5: Call LLM ---
                content = call_llm_with_retries(self.llm, prompt, 5, 25)
                print(f"[DEBUG] Raw LLM output for community {comm_id}:\n{content}\n")
    
                # --- Step 6: Parse JSON output ---
                try:
                    cleaned = safe_json(content)
                    parsed = json.loads(cleaned)
                    summaries[comm_id] = parsed
                
                    # --- Clean rating ---
                    try:
                        rating = float(parsed.get("rating", 0.0))
                    except (ValueError, TypeError):
                        rating = 0.0
                
                    # --- Clean findings into strings ---
                    findings_list = []
                    for f in parsed.get("findings", []):
                        if isinstance(f, dict):
                            summary = str(f.get("summary", "")).strip()
                            explanation = str(f.get("explanation", "")).strip()
                            if summary or explanation:
                                combined = f"{summary} — {explanation}" if explanation else summary
                                findings_list.append(combined)
                        elif isinstance(f, str):
                            findings_list.append(f.strip())
                
                    # --- Write back to Neo4j ---
                    self._run(
                        """
                        MATCH (c:Community {id: $comm_id})
                        SET c.summary = $exec_summary,
                            c.findings = $findings,
                            c.rating = $rating,
                            c.title = $title
                        """,
                        {
                            "comm_id": comm_id,
                            "exec_summary": parsed.get("summary", ""),
                            "findings": findings_list,  # always list[str]
                            "rating": rating,           # always float
                            "title": parsed.get("title", f"Community {comm_id}"),
                        }
                    )
                
                    print(f"✅ Community {comm_id} summary stored in Neo4j.")
                
                except Exception as e:
                    print(f"⚠️ Community {comm_id} failed to parse JSON: {e}")
                    summaries[comm_id] = {"raw": content}

    
            except Exception as e:
                print(f"⚠️ Error summarizing community {comm_id}: {e}")
    
        return summaries


    def load_entity_to_community_map(self):
        """
        Loads the entity-to-community relationships from our Neo4j graph into memory.
        """
        results = self._run(
            """
            MATCH (e:Entity)-[:BELONGS_TO]->(c:Community)
            RETURN e.name AS entity, c.title AS community
            """
        )
    
        self.entity_to_community = {
            row["entity"]: row["community"] for row in results
        }



    def get_top_k_entities_from_query(
        self, query: str, k: int = 5, community_filter: Optional[Set[str]] = None
    ) -> List[Tuple[str, float]]:
        """
        Return top-k most semantically similar entities to the input query using cosine similarity.
        """
        if not self.entity_embeddings:
            raise ValueError("Entity embeddings not loaded. Make sure to run load_entity_embeddings() in __init__.")
    
        if community_filter and not hasattr(self, "entity_to_community"):
            raise ValueError("Entity-to-community mapping not loaded. Run load_entity_to_community_map() first.")
    
        # embed query
        query_vec = self.embed_model.encode(query, convert_to_numpy=True)
    
        similarities = []
        for name, vec in self.entity_embeddings.items():
            if community_filter:
                community = self.entity_to_community.get(name)
                if community not in community_filter:
                    continue  # skip if not in filter
            similarity = self.cosine_similarity(query_vec, vec)
            similarities.append((name, similarity))
    
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:k]


    def get_top_k_communities_from_query(
        self, query: str, k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Return top-k most semantically similar communities to the input query using cosine similarity.
        """
        if not self.community_embeddings:
            raise ValueError("Community embeddings not loaded. Make sure to run load_community_embeddings() in __init__.")
    
        # embed query
        query_vec = self.embed_model.encode(query, convert_to_numpy=True)
    
        similarities = []
        for name, vec in self.community_embeddings.items():
            similarity = self.cosine_similarity(query_vec, vec)
            similarities.append((name, similarity))
    
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:k]


    def load_community_embeddings(self, summaries: dict):
        """
        Create embeddings for each community based on its summary text
        and store them in Neo4j
        """
        for comm_id, data in summaries.items():
            # Build text for embedding (exec summary only or combined)
            summary_text = data.get("summary", "")
            findings = data.get("findings", [])
            
            # optional: include findings summaries in the embedding
            findings_text = " ".join(
                f.get("summary", "") for f in findings if isinstance(f, dict)
            )
            
            full_text = (summary_text + " " + findings_text).strip()
            if not full_text:
                continue  # skip empty
    
            # encode
            emb = self.embed_model.encode(full_text, convert_to_numpy=True).tolist()
    
            # save to Neo4j
            self._run(
                """
                MATCH (c:Community {id: $comm_id})
                SET c.embedding = $embedding
                """,
                {
                    "comm_id": comm_id,
                    "embedding": emb
                }
            )

            self.community_embeddings[comm_id] = emb

    
    def load_community_embeddings_from_db(self):
        """
        Load community embeddings from Neo4j into memory for querying.
        """
        results = self._run("MATCH (c:Community) RETURN c.id AS id, c.embedding AS emb")
        self.community_embeddings = {
            r["id"]: r["emb"] for r in results if r.get("emb") is not None
        }


    def cosine_similarity(self, a, b):
        a, b = np.array(a), np.array(b)
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)




    def answer_query(self, query: str, k: int = 5, phase1_threshold: float = 0.95) -> str:
        """
        Answer a user query using 2-phase reasoning.
        1. Use community summaries for fast, high-level response
        2. Use 2-hop entity traversal to find chunk-level evidence if needed
        """
        print("\n========== PHASE 1: Community-level Retrieval ==========")
        print(f"[DEBUG] Original query: {query}")
    
        # Phase 1: Semantic anchoring to community summaries (by ID)
        top_comms = self.get_top_k_communities_from_query(query, k=k)
        print(f"[DEBUG] Top communities by similarity: {top_comms}")
        anchor_comm_ids = [comm_id for comm_id, _ in top_comms]
        print(f"[DEBUG] Anchor community IDs: {anchor_comm_ids}")
    
        if not anchor_comm_ids:
            return "No semantically relevant entities found in the graph."
    
        # --- ID -> Title lookup for better debug clarity ---
        id_to_title = {
            row["id"]: row["title"]
            for row in self._run("MATCH (c:Community) RETURN c.id AS id, c.title AS title")
        }
        anchor_comm_titles = [
            id_to_title.get(comm_id, f"Community {comm_id}") for comm_id in anchor_comm_ids
        ]
        print(f"[DEBUG] Anchor community titles: {anchor_comm_titles}")
    
        # Retrieve summaries
        community_result = self._run(
            """
            MATCH (c:Community)
            WHERE c.id IN $community_ids
            RETURN c.id AS com_id, c.title AS title, c.summary AS summary,
                   c.findings AS findings, c.rating AS rating
            """,
            {"community_ids": anchor_comm_ids}
        )
    
        print(f"[DEBUG] Retrieved {len(community_result)} community rows from Neo4j.")
        community_chunks = []
        for row in community_result:
            title = row.get("title") or "Unknown Community"
            exec_summary = row.get("summary")
            findings = row.get("findings", [])
            rating = row.get("rating", "N/A")
    
            combined_text = f"[{title}] (rating={rating})\n{exec_summary}"
            for f in findings:
                if isinstance(f, dict):
                    summary = f.get("summary", "")
                    explanation = f.get("explanation", "")
                    combined_text += f"\n- {summary} — {explanation}".strip(" —")
                elif isinstance(f, str):
                    combined_text += f"\n- {f}"
            community_chunks.append(combined_text)
    
        summary_context = "\n\n".join(community_chunks)
        print(f"[DEBUG] Community summaries added to context:\n{summary_context}")
    
        # --- Phase 1 LLM ---
        prompt_1 = f"""
        You are a helpful and knowledgeable assistant designed to reason over a knowledge graph
        where edges are inferred from text rather than verb operators.
        Be concise but detailed. Prefer clarity over verbosity.
        Give an answer to the user query based on the context.
    
        Context chunks:
        {summary_context}
    
        Query:
        {query}
    
        Output:
        """
        phase1_answer = call_llm_with_retries(self.llm, prompt_1)
        print(f"[DEBUG] Phase 1 answer:\n{phase1_answer}")
    
        # --- Score Phase 1 ---
        scoring_prompt = f"""
        Rate how well the following answer addresses the query on a scale from 0.0 (not at all)
        to 1.0 (perfectly). Be strict and do not return anything other than a numeric score.
    
        Query: {query}
        Answer: {phase1_answer}
    
        Score:
        """
        score_str = call_llm_with_retries(self.llm, scoring_prompt)
        print(f"[DEBUG] Raw score_str from LLM: {score_str}")
    
        match = re.search(r"([01](?:\.\d+)?)", score_str)
        score = float(match.group(1)) if match else 0.0
        print(f"[DEBUG] Phase 1 relevance score (parsed): {score}")
    
        if score >= phase1_threshold:
            return phase1_answer

        sample_entities = self._run("MATCH (e:Entity) RETURN e.name LIMIT 20;")
        print(f"[DEBUG] Sample entities from DB: {[row['e.name'] for row in sample_entities]}")

    
        print("\n========== PHASE 2: Entity-level Reasoning ==========")
    
        # Phase 2: Entity extraction
        anchor_entities = self.get_top_k_entities_from_query(
            query, k=k, community_filter=set(anchor_comm_titles)   # FIXED
        )
        anchor_entity_names = [name for name, _ in anchor_entities]
        print(f"[DEBUG] Anchor entities: {anchor_entities}")
    
        # Retrieve chunks
        chunk_result = self._run(
            """
            MATCH (e:Entity)-[r1:RELATION*0..2]-(e2:Entity)<-[m:MENTIONS]-(c:Chunk)
            WHERE e.name IN $entities
            WITH c, reduce(s = 0.0, rel IN r1 | s + toFloat(coalesce(rel.strength, 1.0))) / 
                    (CASE WHEN size(r1) > 1 THEN size(r1) ELSE 1 END) AS path_strength
            WITH c.id AS chunk_id, c.text AS text, SUM(path_strength) AS total_strength
            RETURN chunk_id, text, total_strength
            ORDER BY total_strength DESC
            """,
            {"entities": anchor_entity_names}
        )
        chunk_result = list(chunk_result)
        print(f"[INFO] Retrieved {len(chunk_result)} chunks total.")
    
        if not chunk_result:
            print("[DEBUG] No chunks found, returning Phase 1 answer.")
            return phase1_answer or "No relevant chunks found for deeper analysis."
    
        texts = [rec["text"] for rec in chunk_result]
        if not texts:
            return "No related text found in the knowledge graph for those entities."
    
        # Embedding scoring
        query_emb = self.embed_model.encode(query, convert_to_numpy=True)
        chunk_embs = self.embed_model.encode(texts, convert_to_numpy=True)
    
        cosine_scores = np.dot(chunk_embs, query_emb) / (
            np.linalg.norm(chunk_embs, axis=1) * np.linalg.norm(query_emb)
        )
    
        scored_chunks = [(rec, cosine_scores[i]) for i, rec in enumerate(chunk_result)]
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
    
        # Token budget
        token_budget = 2000
        final_chunks = []
        for rec, score in scored_chunks:
            if len(" ".join(final_chunks)) >= token_budget:
                break
            context = rec["text"] + "\n\n"
            final_chunks.append(context)
    
        print(f"[INFO] Used {len(final_chunks)} chunks after applying token budget.")
        print("\n[INFO] Preview of Top 10 Chunks:")
        for idx, (rec, score) in enumerate(scored_chunks[:10], start=1):
            rel_score = float(rec.get("total_strength", 0.0))
            bge_score = float(score)
            preview = rec["text"][:200].replace("\n", " ")
            print(f"{idx}. Chunk {rec['chunk_id']} | RelScore={rel_score:.4f}, BGE={bge_score:.4f}")
            print(f"   Preview: {preview}...")
    
        # Build Phase 2 prompt
        context = "\n\n".join(final_chunks)
        prompt_2 = f"""
        You are a helpful and knowledgeable research assistant.
        Use only the information in the context below to answer the query.
        Do not make up information or assume facts not contained in the context.
        Say "Not found in the context" if true.
    
        Be concise but detailed. Prefer clarity over verbosity.
        Give an answer to the user query based on the context, and focus on specifically addressing the query.
    
        Context:
        {context}
    
        Query:
        {query}
    
        Output:
        """
        print(f"[DEBUG] Phase 2 prompt sent to LLM (truncated preview):\n{prompt_2[:500]}...")
    
        return call_llm_with_retries(self.llm, prompt_2, 5, 30)
