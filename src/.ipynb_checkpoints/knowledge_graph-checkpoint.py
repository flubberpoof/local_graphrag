from pathlib import Path
from typing import Dict, List, Union
import re
import json
from src.llm_utils import call_llm_with_retries

# Entity types
entity_types = ['ORG', 'PERSON', 'GEO', 'EVENT', 'LAW']

def create_knowledge_graph(
    doc_chunks: Dict[str, List[Union[str, object]]],
    llm,
    tuple_delimiter: str = ':::',
    record_delimiter: str = '\n---\n',
    completion_delimiter: str = "***END***"
) -> Dict[str, List[str]]:
    """
    Takes a dictionary of {file_path: [chunks]} and runs GraphRAG extraction on each chunk.
    Returns a dictionary of {file_path: [LLM Outputs]}.
    """

    results = {}

    entity_pattern = re.compile(r'\("entity":::(.*?):::(.*?):::(.*?)\)', re.DOTALL)
    relationship_pattern = re.compile(r'\("relationship":::(.*?):::(.*?):::(.*?):::(.*?)\)', re.DOTALL)

    # Load prompt from file
    prompt_path = Path("prompts/entity_extraction.txt")
    base_prompt = prompt_path.read_text(encoding="utf-8")

    for file_path, chunks in doc_chunks.items():
        print(f"Processing: {file_path}")
        outputs = []

        for i, input_text in enumerate(chunks):
            prompt = base_prompt.format(
                input_text=input_text,
                entity_types=entity_types,
                tuple_delimiter=tuple_delimiter,
                record_delimiter=record_delimiter,
                completion_delimiter=completion_delimiter
            )

            try:
                print(f"Chunk {i+1}/{len(chunks)}")
                output = call_llm_with_retries(llm, prompt, 5, 25)
                outputs.append(output)
                print(output)

                # Parse entities
                for ent_index, match in enumerate(entity_pattern.finditer(output)):
                    try:
                        name, ent_type, desc = match.groups()
                        entity = {
                            "id": f"{Path(file_path).stem}_chunk_{i}_ent_{ent_index}",
                            "name": name.strip(),
                            "type": ent_type.strip(),
                            "description": desc.strip()
                        }
                        with open("output/entities.jsonl", "a", encoding="utf-8") as ef:
                            ef.write(json.dumps(entity) + "\n")
                    except Exception as e:
                        print(f"Entity parse error in chunk {i+1}: {e}")
                        continue

                # Parse relationships
                for rel_index, match in enumerate(relationship_pattern.finditer(output)):
                    try:
                        source, target, desc, strength = match.groups()
                        relationship = {
                            "id": f"{Path(file_path).stem}_chunk_{i}_rel_{rel_index}",
                            "source": source.strip(),
                            "target": target.strip(),
                            "description": desc.strip(),
                            "strength": strength.strip()
                        }
                        with open("output/relationships.jsonl", "a", encoding="utf-8") as rf:
                            rf.write(json.dumps(relationship) + "\n")
                    except Exception as e:
                        print(f"Relationship parse error in chunk {i+1}: {e}")
                        continue

            except Exception as e:
                print(f"Error on chunk {i+1}: {e}")
                continue

        results[file_path] = outputs

    return results
