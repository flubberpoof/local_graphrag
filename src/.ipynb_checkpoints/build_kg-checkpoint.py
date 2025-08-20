import argparse
from src.ingestion import ingest_folder
from src.knowledge_graph import create_knowledge_graph
from src.llm_utils import get_llm

def build_pipeline(data_folder: str):
    print("\n[1] Ingesting documents...")
    docs = ingest_folder(data_folder, extensions=[".pdf"])

    print("\n[2] Extracting entities & relationships...")
    llm = get_llm(provider="ollama", model="llama3", temperature=0)
    create_knowledge_graph(docs, llm)

    print("\n✅ Knowledge graph data created (entities.jsonl & relationships.jsonl)")
    print("⚠️ Now load these into Neo4j with main.py when ready.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build knowledge graph from documents")
    parser.add_argument("--data", type=str, required=True, help="Folder containing PDFs")
    args = parser.parse_args()

    build_pipeline(args.data)