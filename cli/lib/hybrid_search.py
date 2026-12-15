import logging
from torch import device
import os

from .keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch
from pydantic import BaseModel,Field
from langchain_openai import ChatOpenAI
from sentence_transformers import CrossEncoder

RERANKING_PROMPT="""Rate how well this movie matches the search query.

Query: "{query}"
Movie: {title} - {description}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Output ONLY the number in your response, no other text or explanation.

Score:"""
BATCH_RERANKING_PROMPT="""Rank the movies listed below by relevance to the following search query.

Query: "{query}"

Input:
Each item in the list below is a pair `[id, data]`, where `id` is the movie ID and `data` is a dictionary containing `document` (the movie's metadata such as `title` and `description`), `bm25_rank`, `semantic_rank`, and `rrf_score`.

Movies:
{input}

Instructions:
- Judge relevance ONLY using the `document` field (such as `title` and `description`) inside each item's dictionary.
- Completely ignore `bm25_rank`, `semantic_rank`, and `rrf_score` when ranking.
- Return the movie IDs (`id`) ordered from most relevant to least relevant."""

llm = ChatOpenAI(model='gemini-4-hydrogen-low',api_key='123456',base_url='http://127.0.0.1:8317/v1')

class ScoreResponse(BaseModel):
    score : int  = Field(ge=0,le=10,description='Score as per the relevance of the movie to the search query')

class BatchRerankingResponse(BaseModel):
    results: list[int]=Field(description="The list of movie IDs ordered by relevance to the search query, most relevant first.")


def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score

def rrf_score(rank: int, k: int = 60) -> float:
    return 1 / (k + rank)

def normalize(input:list[float])->list[float]:
    max_score = max(input)
    min_score = min(input)
    if min_score==max_score:
        return [1.0 for i in range(len(input))]
    result = []
    for score in input:
        result.append((score-min_score)/(max_score-min_score))
    
    return result

def normalize_scores(input:list[list[float,dict]])->list[list[float,dict]]:
    if not input:
        return []

    normalized_scores = normalize([score for score, _ in input])
    result : list[float,dict] = []
    for (score, doc), normalized_score in zip(input, normalized_scores):
        result.append([normalized_score, doc])

    return result

class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.doc_lengths_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query: str, limit: int) -> list[dict]:
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query: str, alpha: float, limit: int = 5) -> list[list[int,dict]]:
        bm25_score = normalize_scores(self._bm25_search(query,500*limit))
        semantic_search_score = normalize_scores(self.semantic_search.search_chunks(query,500*limit))

        combined_info:dict[int,dict] = {}
        documents_by_id = {document['id']: document for document in self.documents}

        for score,doc in bm25_score:
            result = combined_info.setdefault(
                doc['id'],
                {
                    'document': documents_by_id[doc['id']],
                    'keyword_score': 0.0,
                    'semantic_score': 0.0,
                },
            )
            result['keyword_score'] = score
        for score,doc in semantic_search_score:
            result = combined_info.setdefault(
                doc['id'],
                {
                    'document': documents_by_id[doc['id']],
                    'keyword_score': 0.0,
                    'semantic_score': 0.0,
                },
            )
            result['semantic_score'] = score

        for key in combined_info.keys():
            combined_info[key]['hybrid_score'] = hybrid_score(
                combined_info[key]['keyword_score'],
                combined_info[key]['semantic_score'],
                alpha,
            )

        result = list(sorted(combined_info.items(),reverse=True,key=lambda x:x[1]['hybrid_score']))
        return result[:limit]
        
    def reranking(self,query:str,results:list[list[int,dict]],limit:int)->list[list[int,dict]]:
        reranked_results = []
        structured_llm = llm.with_structured_output(ScoreResponse)
        for id,result in results:
            score = structured_llm.invoke(
                RERANKING_PROMPT.format(query=query,title=result['document']['title'],description=result['document']['description'][:100])
            ).score
            reranked_results.append([score,result,id])
        
        reranked_results = sorted(reranked_results,reverse=True,key=lambda x:x[0])
        final_result:list[list[int,dict]] = []
        for score,result,id in reranked_results:
            if 'rerank_score' not in result:
                result['rerank_score']=score
            final_result.append([id,result])
        

        return final_result[:limit]
        
    def batch_reranking(self,query:str,results:list[list[int,dict]],limit:int):
        batch_results_ids =  llm.with_structured_output(BatchRerankingResponse).invoke(
            BATCH_RERANKING_PROMPT.format(query=query,input=results)
        ).results[:limit]
        map:dict[int,dict] = {id:data for id,data in results}
        final_result = []
        for i in range(len(batch_results_ids)):
            data = map[batch_results_ids[i]]
            print(f"{i+1}. {data['document']['title']}")
            print(f"Re-rank Rank: {i+1}")
            print(f"RRF Score: {data['rrf_score']}")
            print(f"BM25 Rank: {data['bm25_rank']}, Semantic Rank: {data['semantic_rank']}")
            print(f"{data['document']['description']}")
    
    def cross_encoder_reranking(self,query:str,results:list[list[int,dict]],limit:int):
        pairs = []
        for id,data in results:
            pairs.append([query, f"{data['document']['title']} - {data['document']['description']}"])
        
        cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2",device='cpu')
        scores = cross_encoder.predict(pairs)
        for i in range(len(scores)):
            if 'cross_encoder_score' not in results[i][1]:
               results[i][1]['cross_encoder_score']=scores[i]
        
        results = sorted(results,reverse=True,key=lambda x:x[1]['cross_encoder_score'])

        for i in range(limit):
            print(f"{i+1}. {results[i][1]['document']['title']}")
            print(f"Cross Encoder Score: {results[i][1]['cross_encoder_score']}")
            print(f"RRF Score: {results[i][1]['rrf_score']}")
            print(f"BM25 Rank: {results[i][1]['bm25_rank']}, Semantic Rank: {results[i][1]['semantic_rank']}")
            print(f"{results[i][1]['document']['description']}")
        
        logging.info(f"Results after Cross_Encoder_Reranking  : \n\n {results[:limit]}")



    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[list[int,dict]]:
        bm25_score = self._bm25_search(query,500*limit)
        semantic_search_score = self.semantic_search.search_chunks(query,500*limit)
        combined_info:dict[int,dict] = {}
        documents_by_id = {document['id']: document for document in self.documents}
        for i in range(len(bm25_score)):
            result = combined_info.setdefault(bm25_score[i][1]['id'],
            {
                'document':documents_by_id[bm25_score[i][1]['id']],
                'bm25_rank':0,
                'semantic_rank':0,
                'rrf_score':0
            })
            result['bm25_rank']=i+1

        for i in range(len(semantic_search_score)):
            result = combined_info.setdefault(semantic_search_score[i][1]['id'],
            {
                'document':documents_by_id[semantic_search_score[i][1]['id']],
                'bm25_rank':0,
                'semantic_rank':0,
                'rrf_score':0
            })
            result['semantic_rank']=i+1

        for key in combined_info.keys():
            combined_info[key]['rrf_score']=rrf_score(combined_info[key]['semantic_rank'])+rrf_score(combined_info[key]['bm25_rank'])

        result = sorted(combined_info.items(),reverse=True,key=lambda x:x[1]['rrf_score'])
        logging.info(f"Results for RRF Search : \n\n {result[:limit]}")
        return result[:limit]    
