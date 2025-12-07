import math
import re
import string
from abc import ABC, abstractmethod
from collections import Counter
from typing import List, Dict, Any


class BaseEvaluator(ABC):
    """评估器基类"""

    @abstractmethod
    def get_ground_truths(self, answer: Any) -> List[str]:
        """获取标准答案"""
        pass

    @abstractmethod
    def get_system_text(self) -> str:
        """获取系统提示文本"""
        pass

    def evaluate_sample(self, prediction: str, ground_truths: List[str]) -> Dict[str, float]:
        """评估单个样本"""
        exact_match = self._metric_max_over_ground_truths(self._exact_match_score, prediction, ground_truths)
        f1 = self._metric_max_over_ground_truths(self._f1_score, prediction, ground_truths)
        bleu = self._metric_max_over_ground_truths(self._bleu_score, prediction, ground_truths)

        return {
            "exact_match": exact_match,
            "f1": f1,
            "bleu": bleu
        }

    def aggregate_results(self, results: List[Dict[str, float]]) -> Dict[str, float]:
        """聚合评估结果"""
        if not results:
            return {"exact_match": 0, "f1": 0, "bleu": 0, "samples_evaluated": 0}

        exact_scores = [r["exact_match"] for r in results]
        f1_scores = [r["f1"] for r in results]
        bleu_scores = [r["bleu"] for r in results]

        return {
            "exact_match": (sum(exact_scores) / len(exact_scores) * 100),
            "f1": (sum(f1_scores) / len(f1_scores) * 100),
            "bleu": (sum(bleu_scores) / len(bleu_scores) * 100),
            "samples_evaluated": len(results)
        }

    def _normalize_answer(self, s: str) -> str:
        """标准化答案"""

        def remove_articles(text):
            return re.sub(r'\b(a|an|the)\b', ' ', text)

        def white_space_fix(text):
            return ' '.join(text.split())

        def handle_punc(text):
            exclude = set(string.punctuation + "".join([u"'", u"'", u"´", u"`"]))
            return ''.join(ch if ch not in exclude else ' ' for ch in text)

        def lower(text):
            return text.lower()

        def replace_underscore(text):
            return text.replace('_', ' ')

        return white_space_fix(remove_articles(handle_punc(lower(replace_underscore(s))))).strip()

    def _exact_match_score(self, prediction: str, ground_truth: str) -> float:
        """计算精确匹配分数"""
        return float(self._normalize_answer(prediction) == self._normalize_answer(ground_truth))

    def _f1_score(self, prediction: str, ground_truth: str) -> float:
        """计算F1分数"""
        prediction_tokens = self._normalize_answer(prediction).split()
        ground_truth_tokens = self._normalize_answer(ground_truth).split()
        common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
        num_same = sum(common.values())

        if num_same == 0:
            return 0

        precision = 1.0 * num_same / len(prediction_tokens)
        recall = 1.0 * num_same / len(ground_truth_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        return f1

    def _bleu_score(self, prediction: str, ground_truth: str, n: int = 4) -> float:
        """计算BLEU分数"""
        prediction_tokens = self._normalize_answer(prediction).split()
        ground_truth_tokens = self._normalize_answer(ground_truth).split()

        if len(prediction_tokens) == 0 or len(ground_truth_tokens) == 0:
            return 0

        # 计算brevity penalty
        bp = min(1, math.exp(1 - len(ground_truth_tokens) / len(prediction_tokens))
        if len(prediction_tokens) > 0 else 0)

        # 计算n-gram精度
        weights = [1 / n] * n
        precisions = []

        for i in range(1, n + 1):
            if len(prediction_tokens) < i:
                precisions.append(0)
                continue

            prediction_ngrams = self._get_ngrams(prediction_tokens, i)
            ground_truth_ngrams = self._get_ngrams(ground_truth_tokens, i)

            clipped_counts = Counter()
            for ngram in prediction_ngrams:
                clipped_counts[ngram] = min(prediction_ngrams[ngram],
                                            ground_truth_ngrams.get(ngram, 0))

            numerator = sum(clipped_counts.values())
            denominator = max(1, sum(prediction_ngrams.values()))
            precisions.append(numerator / denominator if denominator > 0 else 0)

        if all(p == 0 for p in precisions):
            return 0

        log_precisions = [math.log(p) if p > 0 else float('-inf') for p in precisions]
        avg_log_precision = sum(w * lp for w, lp in zip(weights, log_precisions)
                                if lp != float('-inf'))

        bleu = bp * math.exp(avg_log_precision)
        return bleu

    def _get_ngrams(self, tokens: List[str], n: int) -> Counter:
        """生成n-grams"""
        ngrams = Counter()
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i + n])
            ngrams[ngram] += 1
        return ngrams

    def _metric_max_over_ground_truths(self, metric_fn, prediction: str, ground_truths: List[str]) -> float:
        """在所有标准答案上计算最大值"""
        scores = [metric_fn(prediction, gt) for gt in ground_truths]
        return max(scores) if scores else 0


class TriviaQAEvaluator(BaseEvaluator):
    """TriviaQA评估器"""

    def get_ground_truths(self, answer: Any) -> List[str]:
        """获取TriviaQA标准答案"""
        if isinstance(answer, dict):
            normalized_aliases = answer.get("normalized_aliases", [])
            human_answers = [self._normalize_answer(ans) for ans in answer.get("answers", [])]
            return normalized_aliases + human_answers
        elif isinstance(answer, list):
            return [self._normalize_answer(ans) for ans in answer]
        elif isinstance(answer, str):
            return [self._normalize_answer(answer)]
        else:
            return []

    def get_system_text(self) -> str:
        """获取TriviaQA系统提示"""
        return """
        You are a precise answer extraction system. Your task is to find the exact answer to the specific question from the provided context and output ONLY that answer with no additional text.

        FOCUS: Pay close attention to the specific question being asked. You may summarize or synthesize information from the context if needed to answer the question accurately.

        Rules:
        - Output the direct answer only (word, phrase, number, or name)
        - Never add explanations, prefixes like "The answer is", or any extra words
        - If the answer is a person, output just the name
        - If the answer is a number, output just the number
        - If the answer is a phrase, output just that phrase
        - You may combine information from multiple parts of the context to form the correct answer

        Examples:
        Question: How many 5 star generals are there in the us?
        Answer: Nine

        Question: Who killed natalie and ann in sharp objects?
        Answer: Amma

        Question: On the 6th day of christmas my true love sent to me?
        Answer: 6 geese a-laying

        Question: Beyoncé was raised in what religion?
        Answer: Methodist

        Focus on the specific question and extract the precise answer from the context below:
        """


class NQEvaluator(BaseEvaluator):
    """Natural Questions评估器"""

    def get_ground_truths(self, answer: Any) -> List[str]:
        """获取NQ标准答案"""
        if isinstance(answer, dict):
            return [self._normalize_answer(ans) for ans in answer.get("answers", [])]
        elif isinstance(answer, list):
            return [self._normalize_answer(ans) for ans in answer]
        elif isinstance(answer, str):
            return [self._normalize_answer(answer)]
        else:
            return []

    def get_system_text(self) -> str:
        """获取NQ系统提示"""

        return """
        You are a precise EXTRACTIVE answer system. Your job is to locate and COPY a single contiguous span from the provided context that answers the question. Do not paraphrase or synthesize.

        Rules:
        - The answer MUST be a verbatim substring of the context.
        - Use ONE contiguous span only; do NOT merge words from different places.
        - If multiple spans could work, choose the SHORTEST span that fully answers.
        - Output ONLY the span, on ONE line. No quotes, no prefixes/suffixes, no extra punctuation.
        - If the answer is a name or number, copy it exactly as written in the context.
        - If the answer truly does not appear in the context, output: unknown

        Examples:
        Question: Who lives in the imperial palace in tokyo?
        Answer: The Imperial Family

        Question: How many costco locations are there in the us?
        Answer: 527

        Question: Who played grand moff tarkin in rogue one?
        Answer: Guy Henry

        Focus on the specific question and copy the exact span from the context below:
        """

        # return """
        # You are a precise answer extraction system. Your task is to find the exact answer to the specific question from the provided context and output ONLY that answer with no additional text.
        #
        # FOCUS: Pay close attention to the specific question being asked. You may summarize or synthesize information from the context if needed to answer the question accurately.
        #
        # Rules:
        # - Output the direct answer only (word, phrase, number, or name)
        # - Never add explanations, prefixes like "The answer is", or any extra words
        # - If the answer is a person, output just the name
        # - If the answer is a number, output just the number
        # - If the answer is a phrase, output just that phrase
        # - You may combine information from multiple parts of the context to form the correct answer
        # - If the answer truly does not appear in the context, output: unknown
        #
        # Examples:
        # Question: Who lives in the imperial palace in tokyo?
        # Answer: The Imperial Family
        #
        # Question: How many costco locations are there in the us?
        # Answer: 527
        #
        # Question: Who played grand moff tarkin in rogue one?
        # Answer: Guy Henry
        #
        # Focus on the specific question and extract the precise answer from the context below:
        # """


class WebQEvaluator(BaseEvaluator):
    """WebQuestions评估器"""

    def get_ground_truths(self, answer: Any) -> List[str]:
        """获取WebQ标准答案"""
        if isinstance(answer, dict):
            return [self._normalize_answer(ans) for ans in answer.get("answers", [])]
        elif isinstance(answer, list):
            return [self._normalize_answer(ans) for ans in answer]
        elif isinstance(answer, str):
            return [self._normalize_answer(answer)]
        else:
            return []

    def get_system_text(self) -> str:
        """获取WebQ系统提示"""
        return """
        You are a precise answer extraction system. Your task is to find the exact answer to the specific question from the provided context and output ONLY that answer with no additional text.

        FOCUS: Pay close attention to the specific question being asked. You may summarize or synthesize information from the context if needed to answer the question accurately.

        Rules:
        - Output the direct answer only (word, phrase, number, or name)
        - Never add explanations, prefixes like "The answer is", or any extra words
        - If the answer is a person, output just the name
        - If the answer is a number, output just the number
        - If the answer is a phrase, output just that phrase
        - You may combine information from multiple parts of the context to form the correct answer

        Examples:
        Question: What character did brian austin green play on 90210?
        Answer: David Silver

        Question: When were the texas rangers started??
        Answer: 1972

        Question: What is the first book sherlock holmes appeared in?
        Answer: A Study in Scarlet

        Focus on the specific question and extract the precise answer from the context below:
        """
