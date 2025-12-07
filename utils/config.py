import json
import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class GenerationConfig:
    """生成配置"""
    max_new_tokens: int = 128
    temperature: float = 0.1
    repetition_penalty: float = 1.1
    max_length: int = 32768


@dataclass
class ChunkConfig:
    """分块配置"""
    chunk_size: int = 1024
    chunk_overlap: int = 128
    max_chunks: int = 8
    use_tokenizer: bool = True


@dataclass
class RetrievalConfig:
    """检索配置"""
    doc_num: int = 10
    shard_nums: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])


@dataclass
class EvaluationConfig:
    """评估配置"""
    subset: float = 1.0
    num_samples: Optional[int] = None
    verbose: int = 0
    subset_back_portion: bool = False
    skip_ids: List[str] = field(default_factory=list)


@dataclass
class ModelConfig:
    """模型配置"""
    model_name: str = "Qwen/Qwen3-0.6B"
    device: str = "auto"
    reranker_name: str = "openbmb/MiniCPM-Embedding"
    use_reranker: bool = True
    query_prompt: str = "Instruction: Given a web search query, retrieve relevant passages that answer the query. Query:"


@dataclass
class DataConfig:
    """数据配置"""
    corpus_path: str = ""
    dataset_name: str = "trivia_qa"
    dataset_split: str = "validation"
    api_endpoint: Optional[str] = None


@dataclass
class RAGConfig:
    """RAG评估完整配置"""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    chunking: ChunkConfig = field(default_factory=ChunkConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output_dir: str = "./results"
    experiment_name: str = "rag_eval"

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'RAGConfig':
        """从字典创建配置"""
        # 递归创建子配置对象
        model_config = ModelConfig(**config_dict.get('model', {}))
        data_config = DataConfig(**config_dict.get('data', {}))
        retrieval_config = RetrievalConfig(**config_dict.get('retrieval', {}))
        chunking_config = ChunkConfig(**config_dict.get('chunking', {}))
        generation_config = GenerationConfig(**config_dict.get('generation', {}))
        evaluation_config = EvaluationConfig(**config_dict.get('evaluation', {}))

        return cls(
            model=model_config,
            data=data_config,
            retrieval=retrieval_config,
            chunking=chunking_config,
            generation=generation_config,
            evaluation=evaluation_config,
            output_dir=config_dict.get('output_dir', './results'),
            experiment_name=config_dict.get('experiment_name', 'rag_eval')
        )

    @classmethod
    def from_json(cls, json_path: str) -> 'RAGConfig':
        """从JSON文件加载配置"""
        with open(json_path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'model': {
                'model_name': self.model.model_name,
                'device': self.model.device,
                'reranker_name': self.model.reranker_name,
                'use_reranker': self.model.use_reranker,
                'query_prompt': self.model.query_prompt
            },
            'data': {
                'corpus_path': self.data.corpus_path,
                'dataset_name': self.data.dataset_name,
                'dataset_split': self.data.dataset_split,
                'api_endpoint': self.data.api_endpoint
            },
            'retrieval': {
                'doc_num': self.retrieval.doc_num,
                'shard_nums': self.retrieval.shard_nums
            },
            'chunking': {
                'chunk_size': self.chunking.chunk_size,
                'chunk_overlap': self.chunking.chunk_overlap,
                'max_chunks': self.chunking.max_chunks
            },
            'generation': {
                'max_new_tokens': self.generation.max_new_tokens,
                'temperature': self.generation.temperature,
                'repetition_penalty': self.generation.repetition_penalty,
                'max_length': self.generation.max_length
            },
            'evaluation': {
                'subset': self.evaluation.subset,
                'num_samples': self.evaluation.num_samples,
                'verbose': self.evaluation.verbose,
                'subset_back_portion': self.evaluation.subset_back_portion,
                'skip_ids': self.evaluation.skip_ids
            },
            'output_dir': self.output_dir,
            'experiment_name': self.experiment_name
        }

    def save(self, json_path: str):
        """保存配置到JSON文件"""
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


def create_default_config() -> RAGConfig:
    """创建默认配置"""
    return RAGConfig()


def create_triviaqa_config(corpus_path: str) -> RAGConfig:
    """创建TriviaQA评估配置"""
    config = RAGConfig()
    config.data.corpus_path = corpus_path
    config.data.dataset_name = "trivia_qa"
    config.data.dataset_split = "validation"
    config.retrieval.shard_nums = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    return config


def create_nq_config(corpus_path: str) -> RAGConfig:
    """创建Natural Questions评估配置"""
    config = RAGConfig()
    config.data.corpus_path = corpus_path
    config.data.dataset_name = "nq"
    config.data.dataset_split = "train"
    config.retrieval.shard_nums = [0, 1, 2, 3, 4]
    return config

def create_webq_config(corpus_path: str) -> RAGConfig:
    """创建WebQuestions评估配置"""
    config = RAGConfig()
    config.data.corpus_path = corpus_path
    config.data.dataset_name = "webq"
    config.data.dataset_split = "train"
    config.retrieval.shard_nums = [0, 1, 2, 3, 4]
    return config
