from abc import ABC, abstractmethod
from typing import List, Tuple

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer


class BaseReranker(ABC):
    """重排序器基类"""

    @abstractmethod
    def rerank(self, query: str, documents: List[str], max_docs: int = 5) -> List[str]:
        """重排序文档"""
        pass


class EmbeddingReranker(BaseReranker):
    """基于embedding的重排序器"""

    def __init__(self, model_name: str = "openbmb/MiniCPM-Embedding",
                 device: str = None, use_cosine: bool = False,
                 query_prompt: str = None):
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_cosine = use_cosine
        self.query_prompt = query_prompt or ""
        self.model = self._load_model()

    def _load_model(self):
        """加载sentence transformer模型"""
        model_kwargs = {"torch_dtype": torch.float16}
        model = SentenceTransformer(self.model_name,
                                    trust_remote_code=True,
                                    model_kwargs=model_kwargs
                                    )
        model.to(self.device)
        return model

    @torch.inference_mode()
    def _encode_queries(self, queries: List[str], batch_size: int = 64,
                        show_progress: bool = False) -> torch.Tensor:
        """编码查询"""
        try:
            embs = self.model.encode(
                queries,
                prompt=self.query_prompt if self.query_prompt else None,
                batch_size=batch_size,
                convert_to_tensor=True,
                normalize_embeddings=False,
                show_progress_bar=show_progress,
            )
        except TypeError:
            # 如果模型不支持prompt参数，手动添加prompt
            qtext = [f"{self.query_prompt}{q}" if self.query_prompt else q for q in queries]
            embs = self.model.encode(
                qtext,
                batch_size=batch_size,
                convert_to_tensor=True,
                normalize_embeddings=False,
                show_progress_bar=show_progress,
            )
        return embs

    @torch.inference_mode()
    def _encode_docs(self, docs: List[str], batch_size: int = 128,
                     show_progress: bool = False) -> torch.Tensor:
        """编码文档"""
        embs = self.model.encode(
            docs,
            batch_size=batch_size,
            convert_to_tensor=True,
            normalize_embeddings=False,
            show_progress_bar=show_progress,
        )
        return embs

    def rerank(self, query: str, documents: List[str], max_docs: int = 5) -> List[str]:
        """使用embedding相似度重排序文档"""
        if not documents:
            return []

        # 过滤空文档
        valid_docs = [doc for doc in documents if doc.strip()]
        if not valid_docs:
            return []

        if len(valid_docs) <= max_docs:
            return valid_docs

        try:
            # 编码查询和文档
            q_embs = self._encode_queries([query])
            d_embs = self._encode_docs(valid_docs)

            # 如果使用cosine相似度，需要归一化
            if self.use_cosine:
                q_embs = F.normalize(q_embs, dim=-1)
                d_embs = F.normalize(d_embs, dim=-1)

            # 计算相似度
            similarities = (q_embs @ d_embs.T).squeeze(0)

            # 排序并返回top-k文档
            if len(similarities.shape) == 0:  # 只有一个文档的情况
                similarities = similarities.unsqueeze(0)

            similarities_list = similarities.tolist()
            doc_scores = list(zip(valid_docs, similarities_list))
            doc_scores.sort(key=lambda x: x[1], reverse=True)

            return [doc for doc, _ in doc_scores[:max_docs]]

        except Exception as e:
            print(f"Error in embedding reranking: {e}")
            return valid_docs[:max_docs]

    def batch_rerank(self, queries: List[str], documents_list: List[List[str]],
                     max_docs: int = 5) -> List[List[str]]:
        """批量重排序多个查询的文档"""
        if not queries or not documents_list:
            return []

        try:
            # 编码所有查询
            q_embs = self._encode_queries(queries)
            if self.use_cosine:
                q_embs = F.normalize(q_embs, dim=-1)

            results = []
            for qi, (query, documents) in enumerate(zip(queries, documents_list)):
                if not documents:
                    results.append([])
                    continue

                valid_docs = [doc for doc in documents if doc.strip()]
                if not valid_docs:
                    results.append([])
                    continue

                if len(valid_docs) <= max_docs:
                    results.append(valid_docs)
                    continue

                # 编码当前文档集
                d_embs = self._encode_docs(valid_docs)
                if self.use_cosine:
                    d_embs = F.normalize(d_embs, dim=-1)

                # 计算相似度
                q = q_embs[qi:qi + 1]
                similarities = (q @ d_embs.T).squeeze(0)

                # 排序
                similarities_list = similarities.tolist()
                doc_scores = list(zip(valid_docs, similarities_list))
                doc_scores.sort(key=lambda x: x[1], reverse=True)

                results.append([doc for doc, _ in doc_scores[:max_docs]])

            return results

        except Exception as e:
            print(f"Error in batch embedding reranking: {e}")
            return [docs[:max_docs] for docs in documents_list]


class NoReranker(BaseReranker):
    """无重排序器，直接返回原始文档"""

    def rerank(self, query: str, documents: List[str], max_docs: int = 5) -> List[str]:
        """不进行重排序，直接返回前max_docs个文档"""
        return documents[:max_docs]


class ChunkReranker(BaseReranker):
    """分块重排序器，支持文档分块后重排序"""

    def __init__(self, base_reranker: BaseReranker):
        self.base_reranker = base_reranker

    def rerank_chunks(self, query: str, chunked_docs: List[Tuple[str, int]],
                      max_chunks: int = 10) -> List[str]:
        """重排序分块文档"""
        if not chunked_docs:
            return []

        chunks = [chunk for chunk, _ in chunked_docs]

        if not chunks or all(not chunk.strip() for chunk in chunks):
            return []

        if len(chunks) <= max_chunks:
            return chunks

        try:
            # 使用基础重排序器处理chunks
            if isinstance(self.base_reranker, EmbeddingReranker):
                # 直接使用embedding reranker重排序所有chunks
                reranked_chunks = self.base_reranker.rerank(query, chunks, len(chunks))

                # 优先选择来自不同文档的块
                selected_chunks = []
                selected_doc_indices = set()
                chunk_to_doc = {chunk: doc_idx for chunk, doc_idx in chunked_docs}

                # 首先从不同文档中选择最佳块
                for chunk in reranked_chunks:
                    doc_idx = chunk_to_doc.get(chunk)
                    if doc_idx is not None and doc_idx not in selected_doc_indices and len(
                            selected_chunks) < max_chunks:
                        selected_chunks.append(chunk)
                        selected_doc_indices.add(doc_idx)

                # 填充剩余位置
                if len(selected_chunks) < max_chunks:
                    for chunk in reranked_chunks:
                        if chunk not in selected_chunks and len(selected_chunks) < max_chunks:
                            selected_chunks.append(chunk)

                return selected_chunks
            else:
                # NoReranker情况，从每个文档选择第一个块
                selected_chunks = []
                docs_used = set()
                for chunk, doc_idx in chunked_docs:
                    if doc_idx not in docs_used and len(selected_chunks) < max_chunks:
                        selected_chunks.append(chunk)
                        docs_used.add(doc_idx)
                return selected_chunks

        except Exception as e:
            print(f"Error in chunk ranking: {e}")
            return chunks[:max_chunks]

    def rerank(self, query: str, documents: List[str], max_docs: int = 5) -> List[str]:
        """标准重排序接口"""
        return self.base_reranker.rerank(query, documents, max_docs)


def create_reranker(model_name: str = "openbmb/MiniCPM-Embedding",
                    use_cosine: bool = False,
                    query_prompt: str = None) -> EmbeddingReranker:
    """创建embedding重排序器的便捷函数"""
    return EmbeddingReranker(
        model_name=model_name,
        use_cosine=use_cosine,
        query_prompt=query_prompt
    )
