from openai.types import model
import argparse
from lib.hybrid_search import normalize
from lib.hybrid_search import HybridSearch
from lib.search_utils import movies
from langchain_openai import ChatOpenAI
import logging
from pydantic import BaseModel,Field

llm = ChatOpenAI(model='gemini-4-hydrogen-low',api_key='123456',base_url='http://127.0.0.1:8317/v1')
SPELL_FIX_PROMPT="""Fix any spelling errors in the user-provided movie search query below.
Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
Preserve punctuation and capitalization unless a change is required for a typo fix.
If there are no spelling errors, or if you're unsure, output the original query unchanged.
Output only the final query text, nothing else.
User query: "{query}"
"""
QUERY_REWRITE_PROPMT="""Rewrite the user-provided movie search query below to be more specific and searchable.

Consider:
- Common movie knowledge (famous actors, popular films)
- Genre conventions (horror = scary, animation = cartoon)
- Keep the rewritten query concise (under 10 words)
- It should be a Google-style search query, specific enough to yield relevant results
- Don't use boolean logic

Examples:
- "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
- "movie about bear in london with marmalade" -> "Paddington London marmalade"
- "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

If you cannot improve the query, output the original unchanged.
Output only the rewritten query text, nothing else.

User query: "{query}"
"""
QUERY_EXPANSION_PROPMT="""Expand the user-provided movie search query below with related terms.

Add synonyms and related concepts that might appear in movie descriptions.
Keep expansions relevant and focused.
Output only the additional terms; they will be appended to the original query.

Examples:
- "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
- "action movie with bear" -> "action thriller bear chase fight adventure"
- "comedy with bear" -> "comedy funny bear humor lighthearted"

User query: "{query}"
"""

LLM_EVALUATION_PROPMT = """Rate how relevant each result is to this query on a 0-3 scale:

Query: "{query}"

Results:
{results}

Scale:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant

Do NOT give any numbers other than 0, 1, 2, or 3.

Return the list of integer scores in the `scores` field of the `EvalScore` structured output, in the exact same order the documents were provided."""


def query_correction(query:str)->str:
    return llm.invoke(SPELL_FIX_PROMPT.format(query=query)).content

def query_improvement(query:str)->str:
    return llm.invoke(QUERY_REWRITE_PROPMT.format(query=query)).content

def query_expansion(query:str)->str:
    return llm.invoke(QUERY_EXPANSION_PROPMT.format(query=query)).content

class EvalScore(BaseModel):
    scores:list[int] = Field(description="Give a score between 0-3 to each document depending upon its relevance in answering the query")

def llm_evaluation(query:str,results:list[list[int,dict]])->list[list[int,dict]]:
    response:EvalScore = llm.with_structured_output(EvalScore).invoke(LLM_EVALUATION_PROPMT.format(query=query,results=list(results[i][1]['document'] for i in range(len(results)))))
    scores = response.scores
    idx = 0 
    for id,data in results:
        if 'llm_eval_score' not in data:
            data['llm_eval_score'] = scores[idx]
        idx+=1
    
    return results



def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    normalize_parser = subparsers.add_parser(
        "normalize", help="Normalize a list of scores"
    )
    normalize_parser.add_argument(
        "scores", type=float, nargs="*", help="Scores to normalize"
    )
    weighted_search_parser = subparsers.add_parser(
        "weighted-search", help="Run weighted hybrid search"
    )
    rrf_search_parser = subparsers.add_parser(
        'rrf-search',help="Reciprocal Rank Fusion based Search"
    )
    weighted_search_parser.add_argument("query", type=str, help="Search query")
    weighted_search_parser.add_argument(
        "--alpha", type=float, default=0.5, help="Weight for semantic search"
    )
    weighted_search_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of results"
    )
    rrf_search_parser.add_argument("query", type=str, help="Search query")
    rrf_search_parser.add_argument(
        "--k", type=int, default=60, help="Weight for semantic search"
    )
    rrf_search_parser.add_argument(
        "--limit", type=int, default=5, help="Maximum number of results"
    )
    rrf_search_parser.add_argument(
        "--enhance",
        type=str,
        choices=["spell",'rewrite','expand'],
        help="Query enhancement method",
    )
    rrf_search_parser.add_argument(
        "--rerank-method",
        type=str,
        choices=['individual','batch','cross_encoder'],
        help="rerank using LLM"
    )
    rrf_search_parser.add_argument(
        '--evaluate',
        action="store_true",
        help="Rate the Search Results"
    )

    args = parser.parse_args()

    match args.command:
        case "normalize":
            if args.scores:
                scores = normalize(args.scores)
                for score in scores:
                    print(f"* {score:.4f}")

        case "weighted-search":
            hybrid_search = HybridSearch(movies)
            results = hybrid_search.weighted_search(args.query,args.alpha,args.limit)
            for i in range(len(results)):
                print(f"{i+1}. {results[i][1]['document']['title']}")
                print(f"Hybrid score: {results[i][1]['hybrid_score']}")
                print(f"BM25: {results[i][1]['keyword_score']}, Semantic: {results[i][1]['semantic_score']}")
                print(f"{results[i][1]['document']['description']}")

        case "rrf-search":
            logging.info(f"Original Query: {args.query}")
            if args.enhance=='spell':
                query = query_correction(args.query)
                print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{query}'\n")
                logging.info(f"Enhanced query ({args.enhance}): '{args.query}' -> '{query}'\n")
            else:
                query = args.query
            
            if args.enhance=='rewrite':
                query = query_improvement(args.query)
                logging.info(f"Enhanced query ({args.enhance}): '{args.query}' -> '{query}'\n")
            
            else:
                query = args.query

            if args.enhance=='expand':
                query= query_expansion(args.query)
                logging.info(f"Enhanced query ({args.enhance}): '{args.query}' -> '{query}'\n")
            else:
                query = args.query
            

            hybrid_search = HybridSearch(movies)
            results = hybrid_search.rrf_search(query,args.k,5*args.limit)
            if args.rerank_method=='individual':
                results = hybrid_search.reranking(query,results,args.limit)
            elif args.rerank_method=='batch':
                hybrid_search.batch_reranking(query,results,args.limit)
                exit(0)
            elif args.rerank_method=='cross_encoder':
                hybrid_search.cross_encoder_reranking(query,results,args.limit)
                exit(0)


            for i in range(len(results)):
                print(f"{i+1}. {results[i][1]['document']['title']}")
                if results[i][1].get('rerank_score') is not None:
                    print(f"Re-rank Score: {results[i][1]['rerank_score']}/10")
                print(f"RRF Score: {results[i][1]['rrf_score']}")
                print(f"BM25 Rank: {results[i][1]['bm25_rank']}, Semantic Rank: {results[i][1]['semantic_rank']}")
                print(f"{results[i][1]['document']['description']}")
            
            if args.evaluate:
                results = llm_evaluation(query,results)
                for i in range(len(results)):
                    print(f"{i+1}. {results[i][1]['document']['title']}: {results[i][1]['llm_eval_score']}/3")
            

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()