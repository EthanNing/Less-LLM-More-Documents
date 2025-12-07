import gc
import json
from typing import Dict, List, Any, Optional, Iterator

import torch
from tqdm import tqdm

from utils.config import RAGConfig
from utils.document_processor import process_documents_into_chunks
from .evaluator import BaseEvaluator
from .generator import BaseGenerator
from .reranker import BaseReranker, ChunkReranker
from .retriever import BaseRetriever


class RAGPipeline:
    """RAG评估流水线"""

    def __init__(self,
                 retriever: BaseRetriever,
                 reranker: BaseReranker,
                 generator: BaseGenerator,
                 evaluator: BaseEvaluator,
                 config: RAGConfig):
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator
        self.evaluator = evaluator
        self.config = config

        # 创建分块重排序器
        self.chunk_reranker = ChunkReranker(reranker) if reranker else None

    def run_evaluation(self, dataset: Any) -> Dict[str, Any]:
        """运行完整评估，遍历所有shard_num"""
        print(f"开始RAG评估，将评估 {len(self.config.retrieval.shard_nums)} 个shard")

        results_by_shard = {}
        detailed_results = {}

        for shard_num in self.config.retrieval.shard_nums:
            print(f"\n=== 评估 Shard {shard_num} ===")

            shard_results, shard_details = self._evaluate_single_shard(dataset, shard_num)
            results_by_shard[shard_num] = shard_results
            detailed_results[shard_num] = shard_details

            print(f"Shard {shard_num} 结果: {shard_results}")

            # 清理内存
            torch.cuda.empty_cache()
            gc.collect()

        # 计算汇总结果
        summary_results = self._compute_summary_results(results_by_shard)

        return {
            "results_by_shard": results_by_shard,
            "detailed_results": detailed_results,
            "summary": summary_results,
            "config": self.config.to_dict()
        }

    def _evaluate_single_shard(self, dataset: Any, shard_num: int) -> tuple[Dict[str, float], Dict[str, Any]]:
        """评估单个shard"""
        eval_samples = self._prepare_dataset(dataset)

        results = []
        detailed_results = []
        no_context_count = 0
        max_context_length = 0

        system_text = self.evaluator.get_system_text()

        for sample in tqdm(eval_samples, desc=f"Shard {shard_num}"):
            try:
                result = self._process_single_sample(sample, shard_num, system_text)
                if result is None:
                    no_context_count += 1
                    # continue

                evaluation_result, context_length, sample_details = result
                results.append(evaluation_result)
                detailed_results.append(sample_details)

                if context_length > max_context_length:
                    max_context_length = context_length

            except Exception as e:
                print(f"处理样本时出错: {e}")
                continue

        # 聚合结果
        aggregated_results = self.evaluator.aggregate_results(results)
        aggregated_results["max_context_length"] = max_context_length
        aggregated_results["no_context_count"] = no_context_count
        aggregated_results["shard_num"] = shard_num

        return aggregated_results, detailed_results

    def _process_single_sample(self, sample: Dict[str, Any], shard_num: int,
                               system_text: str) -> Optional[tuple]:
        """处理单个样本"""
        # 获取问题和标准答案
        question, question_id, ground_truths = self._extract_sample_info(sample)

        if not ground_truths:
            return None

        # 检索文档
        contexts = self.retriever.retrieve(question_id, shard_num)
        if contexts:
            # 文档分块
            # chunked_docs = [(doc, idx) for idx, doc in enumerate(contexts)]
            chunked_docs = process_documents_into_chunks(
                documents=contexts,
                chunk_size=self.config.chunking.chunk_size,
                overlap=self.config.chunking.chunk_overlap,
                tokenizer=self.generator.tokenizer if self.config.chunking.use_tokenizer else None,
            )

            # 选择最佳分块
            if self.chunk_reranker and self.config.model.use_reranker:
                selected_chunks = self.chunk_reranker.rerank_chunks(
                    question,
                    chunked_docs,
                    self.config.chunking.max_chunks
                )
            else:
                # 不使用重排序，从每个文档选择第一个分块
                selected_chunks = []
                docs_used = set()
                for chunk, doc_idx in chunked_docs:
                    if doc_idx not in docs_used and len(selected_chunks) < self.config.chunking.max_chunks:
                        selected_chunks.append(chunk)
                        docs_used.add(doc_idx)
        else:
            selected_chunks = []

        # 生成答案
        model_answer, context_length = self.generator.generate(
            query=question,
            context=selected_chunks,
            system_text=system_text,
            **self.config.generation.__dict__
        )

        # 评估
        evaluation_result = self.evaluator.evaluate_sample(model_answer, ground_truths)

        # 详细结果
        sample_details = {
            "question": question,
            "question_id": question_id,
            "model_answer": model_answer,
            "ground_truths": ground_truths,
            "contexts": contexts[:3],  # 只保存前3个上下文以节省空间
            "selected_chunks": selected_chunks[:3],  # 只保存前3个分块
            "evaluation": evaluation_result,
            "shard_num": shard_num
        }

        if self.config.evaluation.verbose > 0:
            print(f"问题: {question}")
            print(f"模型答案: {model_answer}")
            print(f"标准答案: {ground_truths}")
            print(f"F1分数: {evaluation_result['f1']:.3f}")

        return evaluation_result, context_length, sample_details

    def _extract_sample_info(self, sample: Dict[str, Any]) -> tuple:
        """从样本中提取信息"""
        if self.config.data.dataset_name == "trivia_qa":
            question = sample["question"]
            question_id = sample["qid"]
            ground_truths = self.evaluator.get_ground_truths(sample["answers"])
        elif self.config.data.dataset_name == "nq":
            question = sample["question"]
            question_id = int(sample.get("qid", sample.get("id", "")))
            ground_truths = self.evaluator.get_ground_truths(sample["answers"])
        else:
            # 通用处理
            question = sample.get("question", "")
            question_id = int(sample.get("qid", sample.get("id", "")))
            ground_truths = self.evaluator.get_ground_truths(sample.get("answers", []))

        return question, question_id, ground_truths

    def _prepare_dataset(self, dataset: Any) -> List[Dict[str, Any]]:
        """准备数据集"""
        eval_samples = dataset["train"]

        # 应用子集选择
        if self.config.evaluation.subset < 1.0:
            if self.config.evaluation.subset_back_portion:
                total_size = len(eval_samples)
                subset_size = int(total_size * self.config.evaluation.subset)
                start_index = total_size - subset_size
                eval_samples = eval_samples.select(range(start_index, total_size))
            else:
                subset_size = int(len(eval_samples) * self.config.evaluation.subset)
                eval_samples = eval_samples.select(range(subset_size))

        # 应用样本数量限制
        if self.config.evaluation.num_samples is not None:
            eval_samples = eval_samples.select(range(min(self.config.evaluation.num_samples, len(eval_samples))))

        # 过滤跳过的ID
        if self.config.evaluation.skip_ids:
            skip_ids = set(self.config.evaluation.skip_ids)
            if hasattr(eval_samples, 'filter'):
                eval_samples = eval_samples.filter(
                    lambda x: x.get("question_id", "") not in skip_ids
                )
            else:
                eval_samples = [s for s in eval_samples if s.get("question_id", "") not in skip_ids]

        return eval_samples

    def _compute_summary_results(self, results_by_shard: Dict[int, Dict[str, float]]) -> Dict[str, Any]:
        """计算汇总结果"""
        if not results_by_shard:
            return {}

        # 计算平均值
        metric_names = ["exact_match", "f1", "bleu", "samples_evaluated"]
        summary = {}

        for metric in metric_names:
            values = [results[metric] for results in results_by_shard.values() if metric in results]
            if values:
                summary[f"avg_{metric}"] = sum(values) / len(values)
                summary[f"max_{metric}"] = max(values)
                summary[f"min_{metric}"] = min(values)

        # 找到最佳shard
        if "f1" in metric_names:
            f1_scores = [(shard, results.get("f1", 0)) for shard, results in results_by_shard.items()]
            best_shard, best_f1 = max(f1_scores, key=lambda x: x[1])
            summary["best_f1_shard"] = best_shard
            summary["best_f1_score"] = best_f1

        summary["total_shards_evaluated"] = len(results_by_shard)
        summary["shard_list"] = sorted(list(results_by_shard.keys()))

        return summary

    def run_evaluation_static(
            self,
            jsonl_path: str,
            contexts_shard_num: int = 12,
            include_shard0_baseline: bool = True,
    ) -> Dict[str, Any]:
        """
        仅基于 jsonl 的上下文进行评测：
          - shard 0: 空上下文（作为基线）
          - shard {contexts_shard_num}: 使用 jsonl 中的 "answer contexts"
        返回结构与 run_evaluation 对齐：results_by_shard / detailed_results / summary
        """
        print(f"开始 RAG 静态评估（不检索），来源: {jsonl_path}")
        system_text = self.evaluator.get_system_text()

        # 读取所有样本一次，便于双通道（baseline + contexts）复用
        samples = list(self._iter_static_samples(jsonl_path))
        total_lines = len(samples)

        results_by_shard: Dict[int, Dict[str, Any]] = {}
        detailed_results: Dict[int, List[Dict[str, Any]]] = {}

        # -------- Pass A: shard 0 基线（空上下文）--------
        if include_shard0_baseline:
            base_results: List[Dict[str, Any]] = []
            base_details: List[Dict[str, Any]] = []
            max_ctx_len = 0
            skipped = 0

            with tqdm(total=total_lines, desc="[Static] Shard 0 (baseline)", unit="sample") as pbar:
                for sample in samples:
                    try:
                        # 强制空上下文
                        out = self._process_single_sample_static(sample, system_text, override_chunks=[])
                        if out is None:
                            skipped += 1
                        else:
                            eval_res, ctx_len, detail = out
                            # 统一为字符串 question_id，保证后续聚合匹配
                            detail["question_id"] = str(detail.get("question_id", ""))
                            base_details.append(detail)
                            base_results.append(eval_res)
                            if ctx_len > max_ctx_len:
                                max_ctx_len = ctx_len
                    except Exception as e:
                        print(f"[static@0] 处理样本出错(qid={sample.get('qid', '')}): {e}")
                        skipped += 1
                    finally:
                        pbar.update(1)

            agg0 = self.evaluator.aggregate_results(base_results)
            agg0["max_context_length"] = max_ctx_len
            agg0["num_samples"] = total_lines
            agg0["num_skipped"] = skipped
            agg0["shard_num"] = 0

            # 分片键务必用 int
            results_by_shard[0] = agg0
            detailed_results[0] = base_details

        # -------- Pass B: shard {contexts_shard_num} 使用 JSONL 提供的上下文 --------
        ctx_results: List[Dict[str, Any]] = []
        ctx_details: List[Dict[str, Any]] = []
        max_ctx_len = 0
        skipped = 0

        with tqdm(total=total_lines, desc=f"[Static] Shard {contexts_shard_num} (jsonl contexts)",
                  unit="sample") as pbar:
            for sample in samples:
                try:
                    out = self._process_single_sample_static(sample, system_text, override_chunks=None)
                    if out is None:
                        skipped += 1
                    else:
                        eval_res, ctx_len, detail = out
                        # 同样统一 question_id 为字符串
                        detail["question_id"] = str(detail.get("question_id", ""))
                        # 标记 shard
                        detail["shard_num"] = contexts_shard_num
                        ctx_details.append(detail)
                        ctx_results.append(eval_res)
                        if ctx_len > max_ctx_len:
                            max_ctx_len = ctx_len
                except Exception as e:
                    print(f"[static@{contexts_shard_num}] 处理样本出错(qid={sample.get('qid', '')}): {e}")
                    skipped += 1
                finally:
                    pbar.update(1)

        agg_ctx = self.evaluator.aggregate_results(ctx_results)
        agg_ctx["max_context_length"] = max_ctx_len
        agg_ctx["num_samples"] = total_lines
        agg_ctx["num_skipped"] = skipped
        agg_ctx["shard_num"] = contexts_shard_num

        results_by_shard[int(contexts_shard_num)] = agg_ctx
        detailed_results[int(contexts_shard_num)] = ctx_details

        # 汇总
        summary = self._compute_summary_results(results_by_shard)

        return {
            "results_by_shard": results_by_shard,
            "detailed_results": detailed_results,
            "summary": summary,
            "config": self.config.to_dict(),
            "jsonl_path": jsonl_path,
        }

    def _count_jsonl_nonempty_lines(self, jsonl_path: str) -> int:
        cnt = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    cnt += 1
        return cnt

    def _process_single_sample_static(
            self,
            sample: Dict[str, Any],
            system_text: str,
            override_chunks: Optional[List[str]] = None,
    ) -> Optional[tuple]:
        """
        静态单样本处理：
          - 若 override_chunks 为 None，则从 JSONL 的 "answer contexts"/"answer context" 读取；
          - 若 override_chunks 为 []，则使用空上下文（作为 shard 0 基线）。
        返回: (evaluation_result: dict, context_length: int, sample_details: dict)
        """
        question = (sample.get("question") or "").strip()
        question_id = sample.get("qid")
        answers = sample.get("answers")

        if not question or not answers:
            return None

        # 选取上下文
        if override_chunks is not None:
            selected_chunks = override_chunks
        else:
            ctx = sample.get("answer contexts", None)
            if ctx is None and "answer context" in sample:
                ctx = sample["answer context"]
            if isinstance(ctx, str):
                selected_chunks = [ctx]
            elif isinstance(ctx, list):
                selected_chunks = [str(x) for x in ctx]
            else:
                selected_chunks = []

        # 生成
        model_answer, context_length = self.generator.generate(
            query=question,
            context=selected_chunks,
            system_text=system_text,
            **self.config.generation.__dict__
        )

        # 评测
        ground_truths = self.evaluator.get_ground_truths(answers)
        if not ground_truths:
            return None

        evaluation_result = self.evaluator.evaluate_sample(model_answer, ground_truths)

        sample_details = {
            "question": question,
            "question_id": question_id,  # 上层会统一转 str
            "model_answer": model_answer,
            "ground_truths": ground_truths,
            "contexts": None,  # 静态评估无原始检索文档
            "selected_chunks": selected_chunks,
            "evaluation": evaluation_result,
            # "shard_num" 由调用方设置（0 或 contexts_shard_num）
        }

        if getattr(self.config.evaluation, "verbose", 0) > 0:
            print(f"[Static] 问题: {question}")
            print(f"[Static] 模型答案: {model_answer}")
            print(f"[Static] 标准答案: {ground_truths}")
            print(f"[Static] EM: {evaluation_result.get('exact_match', 0.0):.3f}  "
                  f"F1: {evaluation_result.get('f1', 0.0):.3f}")

        return evaluation_result, context_length, sample_details

    def _iter_static_samples(self, jsonl_path: str) -> Iterator[Dict[str, Any]]:
        """逐行读取 JSONL，要求至少包含 qid / question / answers；上下文字段可缺省。"""
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if "qid" not in obj or "question" not in obj or "answers" not in obj:
                        print(f"[static] 第{line_idx}行缺少必要字段(qid/question/answers)，已跳过")
                        continue
                    yield obj
                except Exception as e:
                    print(f"[static] 第{line_idx}行解析失败: {e}")
                    continue
