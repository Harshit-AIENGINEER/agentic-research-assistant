
from langchain_ollama import ChatOllama
from langchain_core.tools import tool


@tool
def search_papers(query: str) -> str:
    """Search for academic papers matching a topic."""
    return f"Mock search result for: {query}"


model = ChatOllama(
    model="gemma3:4b",
    temperature=0,
    base_url="http://localhost:11434",
)

model_with_tools = model.bind_tools([search_papers])

try:
    response = model_with_tools.invoke(
        "You must use the search_papers tool to search for papers "
        "about retrieval augmented generation. Do not answer directly."
    )

    print("Model response:", response.content)
    print("Tool calls:", response.tool_calls)

    if response.tool_calls:
        print("\nSUCCESS: The model returned a structured tool call.")
    else:
        print("\nFAILED: The model did not return a structured tool call.")

except Exception as error:
    print("\nTOOL-CALLING TEST FAILED")
    print(type(error).__name__, error)
