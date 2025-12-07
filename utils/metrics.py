from typing import Dict, List, Any


def compute_average_metrics(results_by_shard: Dict[int, Dict[str, float]]) -> Dict[str, float]:
    """计算跨shard的平均指标"""
    if not results_by_shard:
        return {}

    all_metrics = {}
    metric_names = set()

    # 收集所有指标名称
    for shard_results in results_by_shard.values():
        metric_names.update(shard_results.keys())

    # 计算每个指标的平均值
    for metric_name in metric_names:
        values = [results[metric_name] for results in results_by_shard.values()
                  if metric_name in results]
        if values:
            all_metrics[f"avg_{metric_name}"] = sum(values) / len(values)

    return all_metrics


def compute_best_metrics(results_by_shard: Dict[int, Dict[str, float]]) -> Dict[str, Any]:
    """计算跨shard的最佳指标"""
    if not results_by_shard:
        return {}

    best_metrics = {}
    metric_names = set()

    # 收集所有指标名称
    for shard_results in results_by_shard.values():
        metric_names.update(shard_results.keys())

    # 找到每个指标的最佳值
    for metric_name in metric_names:
        values_with_shard = [(shard, results[metric_name])
                             for shard, results in results_by_shard.items()
                             if metric_name in results]
        if values_with_shard:
            best_shard, best_value = max(values_with_shard, key=lambda x: x[1])
            best_metrics[f"best_{metric_name}"] = best_value
            best_metrics[f"best_{metric_name}_shard"] = best_shard

    return best_metrics


def format_results_table(results_by_shard: Dict[int, Dict[str, float]],
                         metric_names: List[str] = None) -> str:
    """格式化结果为表格字符串"""
    if not results_by_shard:
        return "No results to display"

    if metric_names is None:
        # 自动检测指标名称
        metric_names = set()
        for results in results_by_shard.values():
            metric_names.update(results.keys())
        metric_names = sorted(list(metric_names))

    lines = []

    # ========== 可视化表格 ==========
    lines.append("\n\n=========================== 可视化表格 ===========================")

    # 表头
    header = ["Shard"] + metric_names
    lines.append(" | ".join(f"{col:>10}" for col in header))
    lines.append("-" * (13 * len(header) - 1))

    # 数据行
    for shard in sorted(results_by_shard.keys()):
        results = results_by_shard[shard]
        row = [str(shard)]
        for metric in metric_names:
            value = results.get(metric, 0)
            if isinstance(value, float):
                row.append(f"{value:.4f}")
            else:
                row.append(str(value))
        lines.append(" | ".join(f"{col:>10}" for col in row))

    # ========== Excel拷贝区域 ==========
    lines.append("\n============================ Excel拷贝区域(Tab分隔) ============================")

    # Excel格式表头
    excel_header = ["Shard"] + metric_names
    lines.append("\t".join(excel_header))

    # Excel格式数据行
    for shard in sorted(results_by_shard.keys()):
        results = results_by_shard[shard]
        excel_row = [str(shard)]
        for metric in metric_names:
            value = results.get(metric, 0)
            if isinstance(value, float):
                excel_row.append(f"{value:.4f}")
            else:
                excel_row.append(str(value))
        lines.append("\t".join(excel_row))

    lines.append("=" * 80)
    lines.append("以上内容可直接复制粘贴到Excel中")

    return "\n".join(lines)


def save_detailed_results(results: Dict[str, Any], output_path: str):
    """保存详细结果到文件"""
    import json

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def create_summary_report(results_by_shard: Dict[int, Dict[str, float]],
                          config: Dict[str, Any] = None) -> Dict[str, Any]:
    """创建汇总报告"""
    summary = {
        "results_by_shard": results_by_shard,
        "average_metrics": compute_average_metrics(results_by_shard),
        "best_metrics": compute_best_metrics(results_by_shard),
        "total_shards": len(results_by_shard),
        "shard_list": sorted(list(results_by_shard.keys()))
    }

    if config:
        summary["config"] = config

    return summary
