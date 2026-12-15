from PIL import Image
from sentence_transformers import SentenceTransformer
import numpy as np  
from lib.search_utils import movies

def verify_image_embedding(image_path:str):
    multimodal_search = MultimodalSearch()
    embedding = multimodal_search.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")

def image_search_command(image_path:str):
    multimodal_search = MultimodalSearch(movies)
    return multimodal_search.search_with_image(image_path)


class MultimodalSearch:

    def __init__(self,documents:list[dict],model_name='clip-ViT-B-32'):
        self.model = SentenceTransformer(model_name)
        self.documents = documents
        self.texts = [f"{doc['title']}: {doc['description']}" for doc in documents]
        self.embeddings = self.model.encode(self.texts,show_progress_bar=True)

    
    def embed_image(self,image_path:str):
        image = Image.open(image_path)
        embedding = self.model.encode([image])[0]
        return embedding
    
    def search_with_image(self,image_path:str)->list[list[float,dict]]:
        image_embedding = self.embed_image(image_path)
        scores = []
        for i in range(len(self.documents)):
            score = np.dot(self.embeddings[i],image_embedding)/(np.linalg.norm(image_embedding)*np.linalg.norm(self.embeddings[i]))
            scores.append([score,self.documents[i]])
        
        scores = sorted(scores,reverse=True,key=lambda x:x[0])
        return scores[:5]
