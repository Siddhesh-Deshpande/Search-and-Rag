from sentence_transformers import SentenceTransformer
import numpy as np
import json 
import re
from .search_utils import movies

def semantic_chunk(text: str, max_chunk_size: int = 4, overlap: int = 0) -> list[str]:
    text = text.strip()
    if len(text)==0:
        return []
    sentences = re.split(pattern=r"(?<=[.!?])\s+", string=text)
    # if len(sentences)==1 and sentences[0][-1]!='.' and sentences[0][-1]!='?' and sentences[0][-1]!='!':
    chunks = []
    i = 0
    while i < len(sentences):
        overlapped_sentences = []
        if i >= overlap:
            overlapped_sentences = sentences[i - overlap : i]
        current_sentences = sentences[
            i : min(i + max_chunk_size - len(overlapped_sentences), len(sentences))
        ]
        current_sentences = overlapped_sentences + current_sentences
        content = " ".join(current_sentences).strip()
        if content!='' and content.count(' ')!=len(content):
            chunks.append(content)
        i = min(i + max_chunk_size - len(overlapped_sentences), len(sentences))

    return chunks

def verify_model():
    semanticsearch = SemanticSearch()
    print(f"Model loaded: {semanticsearch.model}")
    print(f"Max sequence length: {semanticsearch.model.max_seq_length}")

def embed_text(text:str):
    semanticsearch = SemanticSearch()
    embedding = semanticsearch.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def verify_embeddings():
    semanticsearch = SemanticSearch()
    documents = movies
    embeddings = semanticsearch.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )

def embed_query_text(query:str):
    semanticsearch = SemanticSearch()
    embeddings = semanticsearch.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embeddings[:3]}")
    print(f"Shape: {embeddings.shape[0]}")

def semantic_search(query:str,limit:int=5):
    semanticsearch = SemanticSearch()
    semanticsearch.load_or_create_embeddings(movies)
    results = semanticsearch.search(query)
    for i in range(len(results)):
        print(f"{i+1}. {results[i][1]['title']} (score: {results[i][0]})\n {results[i][1]['description']}")


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)

def embed_chunks():
    chunkedSemanticSearch = ChunkedSemanticSearch()
    embeddings = chunkedSemanticSearch.load_or_create_chunk_embeddings(movies)
    print(f"Generated {len(embeddings)} chunked embeddings")

def search_chunked(query: str, limit: int = 5) -> None:
    chunked_semantic_search = ChunkedSemanticSearch()
    chunked_semantic_search.load_or_create_chunk_embeddings(movies)
    results = chunked_semantic_search.search_chunks(query, limit)
    for i, result in enumerate(results, start=1):
        print(f"\n{i}. {result[1]['title']} (score: {result[1]['score']:.4f})")
        print(f"   {result[1]['document']}...")

class SemanticSearch:
    def __init__(self,model_name:str='all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name,device='cpu')
        self.embeddings = None
        self.documents = None
        self.document_map = {}

    def generate_embedding(self,text:str):
        if len(text)==0 or text.count(' ')==len(text):
            raise ValueError()
        return self.model.encode([text])[0]

    def build_embeddings(self,documents:list[dict]):
        self.documents = documents
        descriptions = []
        for document in documents:
            self.document_map[document['id']]=document
            descriptions.append(f"{document['title']}: {document['description']}")

        self.embeddings = self.model.encode(descriptions,show_progress_bar=True)
        np.save('cache/movie_embeddings.npy', self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self,documents:list[dict]):
        self.documents = documents
        for document in documents:
            # print(document)
            self.document_map[document['id']]=document

        try:
            self.embeddings = np.load('cache/movie_embeddings.npy')
        except FileNotFoundError:
            self.embeddings = self.build_embeddings(documents)

        if len(self.embeddings)!=len(documents):
            self.embeddings = self.build_embeddings(documents)

        return self.embeddings

    def search(self,query:str,limit:int=5)->list[tuple[float,dict]]:
        if self.embeddings is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")

        query_embedding = self.generate_embedding(query)
        scores:list[tuple[float,dict]] = []
        for i in range(len(self.documents)):
            scores.append((cosine_similarity(query_embedding,self.embeddings[i]),self.documents[i]))

        scores.sort(reverse=True,key=lambda x:x[0])

        return scores[:min(len(scores),limit)]


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None

    def build_chunk_embeddings(self,documents:list[dict])->np.ndarray:
        self.documents = documents
        all_chunks : list[str] = []
        chunk_metadata: list[dict] = []
        for i in range(len(documents)):
            document = documents[i]
            self.document_map[document['id']]=document
            if document['description']=='' or document['description'].count(' ')==len(document['description']):
                continue

            chunks = semantic_chunk(document['description'],max_chunk_size=4,overlap=1)
            all_chunks.extend(chunks)
            for j in range(len(chunks)):
                chunk = chunks[j]
                chunk_metadata.append({
                    'movie_idx':i,
                    'chunk_idx':j,
                    'total_chunks':len(chunks)
                })

        self.chunk_embeddings = self.model.encode(all_chunks)
        self.chunk_metadata = chunk_metadata
        np.save('cache/chunk_embeddings.npy',self.chunk_embeddings)

        with open('cache/chunk_metadata.json','w') as f:
            json.dump({"chunks": self.chunk_metadata, "total_chunks": len(all_chunks)}, f, indent=2)
        
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self,documents:list[dict])->np.ndarray:
        self.documents = documents
        for document in documents:
            self.document_map[document['id']]=document

        try:
            self.chunk_embeddings = np.load('cache/chunk_embeddings.npy')
            with open('cache/chunk_metadata.json','r') as file:
                self.chunk_metadata = json.load(file)["chunks"]

        except FileNotFoundError:
            return self.build_chunk_embeddings(documents)

        return self.chunk_embeddings


    def search_chunks(self,query:str,limit:int=10)->list[list[float,dict]]:
        query_embedding = self.generate_embedding(query)
        chunk_score:list[dict] = []
        movie_max_score: dict[int, float] = {}
        for i in range(len(self.chunk_embeddings)):
            chunk_embedding = self.chunk_embeddings[i]
            cosine_score = cosine_similarity(query_embedding,chunk_embedding)
            movie_idx = self.chunk_metadata[i]['movie_idx']
            chunk_score.append({
                'chunk_idx':self.chunk_metadata[i]['chunk_idx'],
                'movie_idx':movie_idx,
                'score':cosine_score
            })
            if movie_max_score.get(movie_idx) is None or cosine_score>movie_max_score[movie_idx]:
                movie_max_score[movie_idx]=cosine_score

        movie_max_score = dict(sorted(movie_max_score.items(),reverse=True,key=lambda x:x[1]))
        results = []
        for movie_id,movie_score in movie_max_score.items():
            results.append([round(movie_score,3),{
                'id':self.documents[movie_id]['id'],
                'title':self.documents[movie_id]['title'],
                'document':self.documents[movie_id]['description'][:100],
                'score':round(movie_score,3)
            }])
        return results[:limit]

        
