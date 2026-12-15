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

SUMMARIZATION_PROMPT="""Provide information useful to the query below by synthesizing data from multiple search results in detail.

The goal is to provide comprehensive information so that users know what their options are.
Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.

This should be tailored to Webflyx users. Webflyx is a movie streaming service.

Query: {query}

Search results:
{results}

Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:"""

CITATION_INCLUSION_PROPMT="""Answer the query below and give information based on the provided documents.

The answer should be tailored to users of Webflyx, a movie streaming service.
If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

Query: {query}

Documents:
{documents}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources in the format [1], [2], etc. when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the provided documents, say "I don't have enough information"
- Be direct and informative

Answer:"""

QUESTION_ANSWERING_PROPMT = """Answer the user's question based on the provided movies that are available on Webflyx, a streaming service.

Question: {question}

Documents:
{context}

Instructions:
- Answer questions directly and concisely
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Answer:"""

llm = ChatOpenAI(model='gemini-4-hydrogen-low',api_key='123456',base_url='http://127.0.0.1:8317/v1')

def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")
    rag_summarization_parser = subparsers.add_parser(
        'summarize',help="Summarize"
    )
    rag_summarization_parser.add_argument(
        'query',type=str,help="Search Query for RAG"
    )
    rag_summarization_parser.add_argument(
        '--limit',default=10,type=int,help="Limiting the no of search results"
    )
    rag_citation_parser = subparsers.add_parser(
        'citations',help="Citations included in the generated response"
    )
    rag_citation_parser.add_argument(
        'query',type=str,help="Search Query for RAG"
    )
    rag_citation_parser.add_argument(
        '--limit',type=int,default=10,help="Limit the no of search results"
    )
    question_answering_parser = subparsers.add_parser(
        'question',help="QA With Rag Application"
    )
    question_answering_parser.add_argument(
        'question',type=str,help="Question to be answered by our search system"
    )
    question_answering_parser.add_argument(
        '--limit',type=int,default=10,help="limit the no of search results"
    )


    args = parser.parse_args()
    hybrid_search = HybridSearch(movies)
    match args.command:
        case "rag":
            query = args.query  
            results = hybrid_search.rrf_search(query,60,10)
            response = llm.invoke(GENERATION_PROMPT.format(query=query,docs=list(results[i][1]['document'] for i in range(len(results))))).content
            print(response)
        case 'summarize':
            results = hybrid_search.rrf_search(args.query,60,args.limit)
            response = llm.invoke(SUMMARIZATION_PROMPT.format(query=args.query,results=list(results[i][1]['document'] for i in range(len(results))))).content
            print(response)

        case 'citations':
            results = hybrid_search.rrf_search(args.query,60,args.limit)
            response = llm.invoke(CITATION_INCLUSION_PROPMT.format(query=args.query,documents=list(results[i][1]['document'] for i in range(len(results))))).content
            print(response)

        case 'question':
            results = hybrid_search.rrf_search(args.question,60,args.limit)
            response = llm.invoke(QUESTION_ANSWERING_PROPMT.format(question=args.question,context=list(results[i][1]['document'] for i in range(len(results))))).content
            print(response)

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()