import re
import time
from typing import Union
from langchain_community.chat_models import ChatOllama
from langchain_openai import ChatOpenAI

def get_llm(provider: str = "ollama", model: str = "llama3", temperature: float = 0):
    """
    Factory function to create an LLM instance.

    Args:
        provider (str): "ollama" or "openai"
        model (str): Model name
        temperature (float): Sampling temperature

    Returns:
        LangChain chat model instance
    """
    if provider.lower() == "ollama":
        return ChatOllama(model=model, temperature=temperature)
    elif provider.lower() == "openai":
        return ChatOpenAI(model=model, temperature=temperature)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
        

def safe_json(response: str) -> str:
    """
    Extract a JSON string from a potentially messy LLM output.
    Tries both fenced (```json ... ```) and bare {...} blocks.
    """
    # Normalize fenced output first
    response = response.replace("```json", "```").replace("```JSON", "```")

    # Case 1: fenced JSON ``` ... ```
    match = re.search(r"```\s*({.*?})\s*```", response, re.DOTALL)
    if match:
        return match.group(1)

    # Case 2: bare JSON (just {...})
    match = re.search(r"({.*})", response, re.DOTALL)
    if match:
        return match.group(1)

    raise ValueError("No JSON block found.")


def call_llm_with_retries(llm, prompt, max_retries: int = 5, delay_seconds: int = 25):
    """
    Call an LLM with retries to handle 'TooManyRequests' or similar errors.

    Args:
        llm: LLM instance with an .invoke() method.
        prompt: Prompt text or object to send to the LLM.
        max_retries (int): Number of retry attempts.
        delay_seconds (int): Delay between retries in seconds.

    Returns:
        str: LLM's response content.

    Raises:
        Exception: If the LLM call fails after max_retries.
    """
    for attempt in range(1, max_retries + 1):
        try:
            llm_call = llm.invoke(prompt)
            return llm_call.content
        except Exception as e:
            print(f"Attempt {attempt}: LLM call failed: {e}")
            if attempt == max_retries:
                raise
            print(f"Retrying in {delay_seconds} seconds...")
            time.sleep(delay_seconds)
