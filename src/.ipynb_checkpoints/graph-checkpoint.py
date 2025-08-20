from neo4j import GraphDatabase
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

URI = os.getenv("NEO4J_URI")
USER = os.getenv("NEO4J_USER")
PWD = os.getenv("NEO4J_PASSWORD")

def get_neo4j_driver():
    """
    Create and return a Neo4j driver instance.
    """
    driver = GraphDatabase.driver(URI, auth=(USER, PWD))
    try:
        driver.verify_connectivity()
        print("✅ Connected to Neo4j")
    except Exception as e:
        print(f"❌ Connection failed: {e}")
    return driver

if __name__ == "__main__":
    driver = get_neo4j_driver()
    driver.close()
