# answer_query.py
import argparse
import os
from dotenv import load_dotenv

from src.graphrag import GraphRAG
from src.llm_utils import get_llm


def run_answer_query(query: str):
    """
    Fast query runner:
    - Loads community embeddings & entity-community map from Neo4j
    - Runs answer_query()
    """
    load_dotenv()
    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_user = os.getenv("NEO4J_USER")
    neo4j_pass = os.getenv("NEO4J_PASSWORD")

    # init GraphRAG + LLM
    llm = get_llm(provider="ollama", model="llama3", temperature=0)
    rag = GraphRAG(uri=neo4j_uri, user=neo4j_user, password=neo4j_pass, llm=llm)

    # Load embeddings + map (already stored in Neo4j from build phase)
    rag.load_community_embeddings_from_db()
    rag.load_entity_to_community_map()

    # Answer
    answer = rag.answer_query(query)
    print(f"\n=== Final Answer ===\n{answer}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Answer query using prebuilt communities")
    parser.add_argument("--query", type=str, required=True, help="Query to run against the KG")
    args = parser.parse_args()

    run_answer_query(args.query)
