import os, time
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
PRIMARY = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK = os.getenv("GEMINI_FALLBACK_MODEL", PRIMARY)


def get_llm(model: str | None = None):
    return ChatGoogleGenerativeAI(model=model or PRIMARY, temperature=0)


def structured_call(schema, messages, retries: int = 3):
    """Call the LLM and return a validated Pydantic object.
    Retries with backoff, then falls back to a second model."""
    last = None
    for model in dict.fromkeys([PRIMARY, FALLBACK]):
        llm = get_llm(model).with_structured_output(schema)
        for i in range(retries):
            try:
                out = llm.invoke(messages)
                if out is not None:
                    return out
            except Exception as e:
                last = e
                time.sleep(2 ** i)
    raise RuntimeError(f"LLM failed after retries: {last}")