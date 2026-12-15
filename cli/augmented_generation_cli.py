from langchain_openai import ChatOpenAI
import argparse
from lib.search_utils import movies
from lib.hybrid_search import HybridSearch
from pydantic import BaseModel,Field

GENERATION_PROMPT = """You are a RAG agent for Webflyx, a movie streaming service.
Your task is to provide a natural-language answer to the user's query based on documents retrieved during search.
Provide a comprehensive answer that addresses the user's query.

Query: {query}

Documents:
{docs}

Answer:"""

llm = ChatOpenAI(model='gemini-4-hydrogen-low',api_key='123456',base_url='http://127.0.0.1:8317/v1')

def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    args = parser.parse_args()
    hybrid_search = HybridSearch(movies)
    match args.command:
        case "rag":
            query = args.query  
            results = hybrid_search.rrf_search(query,60,10)
            response = llm.invoke(GENERATION_PROMPT.format(query=query,docs=list(results[i][1]['document'] for i in range(len(results))))).content
            print(response)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()