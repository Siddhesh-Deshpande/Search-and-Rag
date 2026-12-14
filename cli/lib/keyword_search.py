from .search_utils import movies
import string
from nltk.stem import PorterStemmer
import pickle
from pathlib import Path
from sortedcontainers import SortedSet
from collections import Counter
import math
import os
import statistics

#Constants
BM25_K1 = 1.5
BM25_B = 0.75
stemmer = PorterStemmer()
stop_words = []

def load_initialize_stop_words():
    global stop_words
    if len(stop_words)!=0:
        return 
    with open('data/stopwords.txt','r',encoding='utf-8') as file:
        
        stop_words = file.read().splitlines()
        for i in range(len(stop_words)):
            stop_words[i]=remove_punctuation(stop_words[i].lower())


def filter_stop_words(words:list[str])->list[str]:
    final_list = []
    for word in words:
        if word not in stop_words:
            final_list.append(stemmer.stem(word))
    return final_list

def tokenization(text:str)->list[str]:
    words = filter_stop_words(list(text.split()))
    return words

def remove_punctuation(text:str)->str:
    final_text = ""
    for c in text:
        if c in string.punctuation:
            final_text+=''
        else:
            final_text+=c
    
    return final_text

def tokenize_single_term(term:str)->str:
    tokenized_term = tokenization(term)
    if len(tokenized_term)>1:
        raise Exception("Tokenization of a single term produced more than one term.")
    
    return tokenized_term[0]

def search(query: str,invertedIndex:InvertedIndex)->list[dict]:
    load_initialize_stop_words()
    query_words = tokenization(remove_punctuation(query.lower()))
    invertedIndex.load()
    results :set[int] = set()
    for query_word in query_words:
        movies_ids = invertedIndex.get_documents(query_word)
        for movie_id in movies_ids:
            if len(results)<5:
                results.add(movie_id)
        if len(results)==5:
            break
    resulting_movies:list[dict] = []
    for movie_id in results:
        resulting_movies.append(invertedIndex.docmap[movie_id])
            
    return resulting_movies


class InvertedIndex:
    def __init__(self):
        self.term_frequencies:dict[int,Counter[str]] = {}
        self.index: dict[str, SortedSet[int]] = {}
        self.docmap: dict[int, dict] = {}
        self.doc_lengths : dict = {}
        self.doc_lengths_path = os.path.join('cache','doc_lengths.pkl')

    def __get_avg_doc_length(self)->float:
        if len(self.doc_lengths)==0:
            return 0.0
        count :int = len(self.doc_lengths)
        total : int = sum(self.doc_lengths.values())
        return float(total/(count*1.0))
    
    def __add_document(self, doc_id, text):
        words = tokenization(remove_punctuation(text.lower()))
        for word in words:
            self.index.setdefault(word, SortedSet()).add(doc_id)
        
        self.term_frequencies[doc_id]=Counter(words)
        self.doc_lengths[doc_id] = len(words)

    def get_documents(self,term)->list[int]:
        if self.index.get(term) is None:
            return []

        return list(self.index[term])

    def build(self):
        load_initialize_stop_words()
        for movie in movies:
            self.__add_document(movie['id'],f"{movie['title']} {movie['description']}")
            self.docmap[movie['id']]=movie

    def save(self):
        Path('cache').mkdir(exist_ok=True,parents=True)
        with open('cache/index.pkl','wb') as file:
            pickle.dump(self.index,file)

        with open('cache/docmap.pkl','wb') as file:
            pickle.dump(self.docmap,file)

        with open('cache/term_frequencies.pkl','wb') as file:
            pickle.dump(self.term_frequencies,file)

        with open('cache/doc_lengths.pkl','wb') as file:
            pickle.dump(self.doc_lengths,file)
    def build_command(self):
        self.build()
        self.save()

    def load(self):
        try :
            with open('cache/index.pkl','rb') as file:
                self.index = pickle.load(file)
        except FileNotFoundError :
            raise FileNotFoundError 

        try:
            with open('cache/docmap.pkl','rb') as file:
                self.docmap = pickle.load(file)
        except FileNotFoundError:
            raise FileNotFoundError
        try:
            with open('cache/term_frequencies.pkl','rb') as file:
                self.term_frequencies = pickle.load(file)
        except FileNotFoundError:
            raise FileNotFoundError
        try:
            with open('cache/doc_lengths.pkl','rb') as file:
                self.doc_lengths = pickle.load(file)
        except FileNotFoundError:
            raise FileNotFoundError

    def get_tf(self,doc_id:int,term:str)->int:

        if self.term_frequencies[doc_id].get(term) is None:
            return 0

        return self.term_frequencies[doc_id][term]
    def get_bm25_idf(self,term:str)->float:
        N = len(self.docmap)
        df = len(self.get_documents(term))
        return math.log((N-df+0.5)/(df+0.5)+1)

    def bm25_idf_command(self,term:str)->float:
        self.load()
        term = tokenize_single_term(term)
        return float(self.get_bm25_idf(term))
    
    def get_bm25_tf(self,doc_id,term,k1=BM25_K1,b=BM25_B)->float:
        tf = self.get_tf(doc_id,term)
        length_norm = 1-b + b*(self.doc_lengths[doc_id]/self.__get_avg_doc_length())
        return float(tf*(k1+1)/(tf+k1*length_norm))

    def bm25_tf_command(self,doc_id:int,term:str,k1:float=BM25_K1,b=BM25_B)->float:
        self.load()
        term = tokenize_single_term(term)
        return  self.get_bm25_tf(doc_id,term,k1,b)

    def bm25(self,doc_id:int,term:str)->float:
        return self.get_bm25_tf(doc_id,term)*self.get_bm25_idf(term)

    def bm25_search(self,query:str,limit:int=5)->list[list[float,dict]]:
        query_words = tokenization(remove_punctuation(query.lower()))
        scores : dict[int,float] = {}
        for doc_id in self.docmap.keys():
            score:float = 0
            for query_word in query_words:
                score+=self.bm25(doc_id,query_word)
            
            scores[doc_id]=score

        scores = dict(sorted(scores.items(),reverse=True,key=lambda x:x[1]))

        docs = []
        for key,value in scores.items():
            docs.append([value,self.docmap[key]])
            if len(docs)==limit:
                break
        return docs

