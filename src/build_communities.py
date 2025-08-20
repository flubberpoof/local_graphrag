# build_communities.py
import argparse
import json
import os
from collections import defaultdict
from dotenv import load_dotenv

from src.ingestion import ingest_folder
from src.graphrag import GraphRAG
from src.llm_utils import get_llm


def build_pipeline(data_folder: str):
    """
    One-time pipeline:
    - Ingest documents
    - Build schema
    - Link entities + relationships
    - Detect & summarize communities
    - Store embeddings + entity-community map in Neo4j
    """

    # --- Load environment variables ---
    load_dotenv()
    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_user = os.getenv("NEO4J_USER")
    neo4j_pass = os.getenv("NEO4J_PASSWORD")

    # --- Check KG prerequisite files ---
    entity_file = "output/entities.jsonl"
    relationship_file = "output/relationships.jsonl"

    if not os.path.exists(entity_file) or not os.path.exists(relationship_file):
        raise FileNotFoundError(
            f"Missing KG files. Please run `python -m src.build_kg --data {data_folder}` first.\n"
            f"Expected files: {entity_file}, {relationship_file}"
        )

    print("\n[1] Ingesting documents (for chunks only)...")
    docs = ingest_folder(data_folder, extensions=[".pdf"])

    print("\n[2] Initializing GraphRAG + LLM...")
    llm = get_llm(provider="ollama", model="llama3", temperature=0)
    rag = GraphRAG(uri=neo4j_uri, user=neo4j_user, password=neo4j_pass, llm=llm)

    print("\n[3] Creating Neo4j schema...")
    rag.create_schema()

    print("\n[4] Adding documents & chunks...")
    chunk_texts = rag.add_documents_and_chunks(docs)

    print("\n[5] Linking entities to chunks...")
    entity_mapping = defaultdict(list)
    with open(entity_file, "r") as f:
        for line in f:
            record = json.loads(line)
            full_id = record["id"]
            chunk_id = full_id.rsplit("_ent_", 1)[0]
            entity_mapping[chunk_id].append((
                record["name"],
                record.get("type", "UNKNOWN"),
                record.get("description", "No description")
            ))
    rag.link_entities_to_chunks(entity_mapping, chunk_texts)

    print("\n[6] Adding relationships...")
    relationships = []
    with open(relationship_file, "r") as f:
        for line in f:
            relationships.append(json.loads(line))
    rag.add_entity_relationships(relationships)

    print("\n[7] Detecting communities...")
    rag.detect_communities()

    print("\n[8] Creating community nodes & links...")
    rag.create_communities_and_links()

    print("\n[9] Summarizing communities...")
    summaries = rag.summarize_communities()

    print("\n[10] Embedding community summaries...")
    rag.load_community_embeddings(summaries)

    print("\n[11] Loading entity–community map...")
    rag.load_entity_to_community_map()

    print("\n✅ Build phase complete. You can now run queries with `answer_query.py`.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GraphRAG Build Pipeline (one-time heavy process)")
    parser.add_argument("--data", type=str, required=True, help="Folder containing PDFs")
    args = parser.parse_args()

    build_pipeline(data_folder=args.data)
