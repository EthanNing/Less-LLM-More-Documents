import base64
import json
import pickle
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import List, Dict

import requests


class BaseRetriever(ABC):
    """检索器基类"""

    @abstractmethod
    def retrieve(self, query_id: str, shard_num: int, **kwargs) -> List[str]:
        """检索文档"""
        pass


class PrecomputedRetriever(BaseRetriever):
    """预计算语料库检索器"""

    def __init__(self, corpus_path: str):
        self.corpus_path = corpus_path
        self.corpus = self._load_corpus()

    def _load_corpus(self) -> Dict:
        """加载预计算语料库"""
        if not self.corpus_path or self.corpus_path.strip() == "":
            return defaultdict(lambda: defaultdict(lambda: {"results": []}))

        with open(self.corpus_path, 'rb') as fd:
            return pickle.load(fd)

    def retrieve(self, query_id, shard_num: int, **kwargs) -> List[str]:
        """从预计算语料库检索文档"""
        try:
            if self.corpus and isinstance(query_id, int):
                first_key = next(iter(self.corpus.keys()))
                if isinstance(first_key, str):
                    query_id = str(query_id)

            search_results = self.corpus[query_id][shard_num]
            retrieved_documents = search_results.get("results", [])

            # 解码base64文档
            documents = []
            for doc in retrieved_documents:
                if isinstance(doc, str):
                    try:
                        decoded_bytes = base64.b64decode(doc)
                        decoded_json_str = decoded_bytes.decode('utf-8')
                        decoded_dict = json.loads(decoded_json_str)
                        doc_text = decoded_dict.get("Clean-Text", "")
                        documents.append(doc_text)
                    except Exception as e:
                        print(f"Failed to decode document: {e}")
                        continue
                else:
                    doc_text = doc.get("Clean-Text", "")
                    documents.append(doc_text)

            return documents
        except Exception as e:
            print(f"Error loading precomputed corpus: {e}")
            return []


class APIRetriever(BaseRetriever):
    """API检索器"""

    def __init__(self, endpoint: str):
        self.endpoint = endpoint

    def retrieve(self, query: str, shard_num: int, doc_num: int = 5, **kwargs) -> List[str]:
        """通过API检索文档"""
        try:
            search_url = f"{self.endpoint}?query={query}&k={doc_num}"
            response = requests.get(search_url)

            if not response.ok:
                raise Exception(f"Search API responded with status {response.status_code}")

            search_results = response.json()
            retrieved_documents = search_results.get("results", [])

            # 解码文档
            documents = []
            for doc in retrieved_documents:
                if isinstance(doc, str):
                    try:
                        decoded_bytes = base64.b64decode(doc)
                        decoded_json_str = decoded_bytes.decode('utf-8')
                        decoded_dict = json.loads(decoded_json_str)
                        doc_text = decoded_dict.get("text", "")
                        documents.append(doc_text)
                    except Exception as e:
                        print(f"Failed to decode document: {e}")
                        continue
                else:
                    doc_text = doc.get("text", "")
                    documents.append(doc_text)

            return documents
        except Exception as e:
            print(f"Error retrieving documents: {e}")
            return []
