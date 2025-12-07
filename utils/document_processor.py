from typing import List, Tuple

import numpy as np


def chunk_document(text: str, chunk_size: int = 1024, overlap: int = 128) -> List[str]:
    """将文档分块 - 基于字符数的分块"""
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    if text_len <= chunk_size:
        return [text]

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            # 尝试在句子结束处分割
            search_start = max(start, end - chunk_size // 3)
            sentence_end = max(text.rfind('.', search_start, end),
                               text.rfind('?', search_start, end),
                               text.rfind('!', search_start, end))

            if sentence_end > start:
                end = sentence_end + 1
            else:
                # 在空格或换行处分割
                space_end = max(text.rfind(' ', search_start, end),
                                text.rfind('\n', search_start, end))

                if space_end > start:
                    end = space_end + 1

        chunk_text = text[start:end].strip()

        # 【修改】：添加所有非空chunk，暂不过滤长度
        if chunk_text:
            chunks.append(chunk_text)

        # 正确的overlap逻辑
        next_start = end - overlap
        if next_start <= start:
            start = end
        else:
            start = next_start

        # 调整start到完整单词的开头
        if start > 0 and start < text_len:
            if text[start - 1].isalnum() and text[start].isalnum():
                space_pos = start
                while space_pos < text_len and text[space_pos].isalnum():
                    space_pos += 1
                while space_pos < text_len and not text[space_pos].isalnum():
                    space_pos += 1
                start = space_pos

        if start >= text_len:
            break

    # 先合并最后一个短chunk
    if len(chunks) >= 2 and len(chunks[-1]) < chunk_size * 0.5:
        last_chunk = chunks.pop()
        chunks[-1] = chunks[-1] + " " + last_chunk

    filtered_chunks = [c for c in chunks if len(c) >= 10]
    # if len(filtered_chunks) < len(chunks):
    #     print(f"Warning: Filtered out {len(chunks) - len(filtered_chunks)} short chunks")

    return filtered_chunks


def chunk_document_by_tokens(text: str,
                             tokenizer,
                             chunk_size: int = 512,
                             overlap: int = 64) -> List[str]:
    """基于token的文档分块"""
    if not text.strip():
        return []

    tokens = tokenizer(text, add_special_tokens=False).input_ids

    if len(tokens) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))

        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)

        # 添加所有非空chunk
        if chunk_text.strip():
            chunks.append(chunk_text.strip())

        if end >= len(tokens):
            break

        next_start = end - overlap
        if next_start <= start:
            start = end
        else:
            start = next_start

    # 先合并最后一个短chunk
    if len(chunks) >= 2:
        last_chunk_tokens = len(tokenizer(chunks[-1], add_special_tokens=False).input_ids)
        if last_chunk_tokens < chunk_size * 0.5:
            last_chunk = chunks.pop()
            chunks[-1] = chunks[-1] + " " + last_chunk

    # 再过滤掉仍然太短的chunks
    chunks = [c for c in chunks if len(c) >= 10]

    return chunks


def process_documents_into_chunks(documents: List[str],
                                  chunk_size: int = 1024,
                                  overlap: int = 128,
                                  tokenizer=None) -> List[Tuple[str, int]]:
    """将文档列表处理成分块，返回(分块文本, 原文档索引)的列表

    Args:
        documents: 文档列表
        chunk_size: chunk大小（字符数或token数）
        overlap: 重叠大小（字符数或token数）
        tokenizer: 如果提供，则使用token-based chunking；否则使用char-based chunking

    Returns:
        List of (chunk_text, doc_index) tuples
    """
    all_chunks = []

    for doc_idx, doc in enumerate(documents):
        # 跳过空文档
        if not doc or not doc.strip():
            continue

        if tokenizer is not None:
            doc_chunks = chunk_document_by_tokens(text=doc,
                                                  tokenizer=tokenizer,
                                                  chunk_size=chunk_size,
                                                  overlap=overlap)
        else:
            doc_chunks = chunk_document(text=doc,
                                        chunk_size=chunk_size,
                                        overlap=overlap)

        # FIX:额外保护，再次过滤掉过短的chunks
        for chunk in doc_chunks:
            all_chunks.append((chunk, doc_idx))

    return all_chunks


def format_documents_for_context(documents: List[str]) -> str:
    """将文档列表格式化为上下文字符串"""
    context_parts = []

    for i, doc in enumerate(documents):
        if doc.strip():
            context_parts.append(f"Document {i + 1}:\n{doc}\n")

    return "\n".join(context_parts)