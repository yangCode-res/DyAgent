"""
Evaluation & Benchmark Module
评估和对比模块
"""
import json
import time
from typing import List, Dict, Tuple
from collections import defaultdict
import numpy as np
from loguru import logger
from typing import Optional, List, Dict, Tuple, Any, Union  # 需要哪些就导哪些
from models import KnowledgeGraph, Entity, Relation


class KGEvaluator:
    """
    知识图谱评估器
    
    评估指标:
    1. 知识抽取质量 (Precision, Recall, F1)
    2. 效率指标 (处理时间, token消耗)
    3. 图谱质量 (完整性, 一致性, 密度)
    """
    
    def __init__(self):
        self.metrics = {}
    
    def evaluate_extraction_quality(
        self,
        predicted_kg: KnowledgeGraph,
        gold_kg: KnowledgeGraph
    ) -> Dict[str, float]:
        """
        评估知识抽取质量
        
        Args:
            predicted_kg: 预测的知识图谱
            gold_kg: 标注的金标准图谱
        
        Returns:
            包含precision, recall, f1的字典
        """
        logger.info("Evaluating extraction quality...")
        
        # 实体评估
        entity_metrics = self._evaluate_entities(predicted_kg, gold_kg)
        
        # 关系评估
        relation_metrics = self._evaluate_relations(predicted_kg, gold_kg)
        
        # 综合指标
        overall_metrics = {
            "entity_precision": entity_metrics["precision"],
            "entity_recall": entity_metrics["recall"],
            "entity_f1": entity_metrics["f1"],
            "relation_precision": relation_metrics["precision"],
            "relation_recall": relation_metrics["recall"],
            "relation_f1": relation_metrics["f1"],
            "overall_f1": (entity_metrics["f1"] + relation_metrics["f1"]) / 2
        }
        
        logger.info(f"Evaluation results: {overall_metrics}")
        return overall_metrics
    
    def _evaluate_entities(
        self,
        predicted_kg: KnowledgeGraph,
        gold_kg: KnowledgeGraph
    ) -> Dict[str, float]:
        """评估实体抽取"""
        # 提取实体名称集合
        pred_entities = set([e.name.lower() for e in predicted_kg.entities.values()])
        gold_entities = set([e.name.lower() for e in gold_kg.entities.values()])
        
        # 计算交集
        true_positives = len(pred_entities & gold_entities)
        false_positives = len(pred_entities - gold_entities)
        false_negatives = len(gold_entities - pred_entities)
        
        # 计算指标
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives
        }
    
    def _evaluate_relations(
        self,
        predicted_kg: KnowledgeGraph,
        gold_kg: KnowledgeGraph
    ) -> Dict[str, float]:
        """评估关系抽取"""
        # 构建关系三元组集合 (head_name, relation_type, tail_name)
        def make_triple_set(kg: KnowledgeGraph) -> set:
            triples = set()
            for rel in kg.relations:
                if rel.head_entity in kg.entities and rel.tail_entity in kg.entities:
                    head_name = kg.entities[rel.head_entity].name.lower()
                    tail_name = kg.entities[rel.tail_entity].name.lower()
                    triples.add((head_name, rel.relation_type, tail_name))
            return triples
        
        pred_triples = make_triple_set(predicted_kg)
        gold_triples = make_triple_set(gold_kg)
        
        # 计算交集
        true_positives = len(pred_triples & gold_triples)
        false_positives = len(pred_triples - gold_triples)
        false_negatives = len(gold_triples - pred_triples)
        
        # 计算指标
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives
        }
    
    def evaluate_efficiency(
        self,
        processing_time: float,
        num_documents: int,
        num_agents: int,
        total_tokens: Optional[int] = None
    ) -> Dict[str, float]:
        """
        评估效率指标
        
        Args:
            processing_time: 处理时间(秒)
            num_documents: 处理的文档数
            num_agents: 使用的Agent数量
            total_tokens: 总token消耗
        """
        metrics = {
            "processing_time_seconds": processing_time,
            "processing_time_minutes": processing_time / 60,
            "time_per_document": processing_time / num_documents if num_documents > 0 else 0,
            "num_agents_used": num_agents,
        }
        
        if total_tokens:
            metrics["total_tokens"] = total_tokens
            metrics["cost_estimate_usd"] = self._estimate_cost(total_tokens)
        
        logger.info(f"Efficiency metrics: {metrics}")
        return metrics
    
    def _estimate_cost(self, total_tokens: int, model: str = "gpt-4") -> float:
        """估算API成本"""
        # 假设GPT-4价格: $0.03/1K input tokens, $0.06/1K output tokens
        # 简化估算: 平均每个token $0.045
        cost_per_1k = 0.045
        return (total_tokens / 1000) * cost_per_1k
    
    def evaluate_graph_quality(self, kg: KnowledgeGraph) -> Dict[str, float]:
        """
        评估图谱质量
        
        指标:
        1. 完整性: 实体和关系的覆盖度
        2. 一致性: 置信度分布
        3. 密度: 边/节点比例
        4. 连通性: 连通组件数量
        """
        logger.info("Evaluating graph quality...")
        
        num_entities = len(kg.entities)
        num_relations = len(kg.relations)
        
        # 密度
        density = num_relations / num_entities if num_entities > 0 else 0
        
        # 平均置信度
        entity_confidences = [e.confidence for e in kg.entities.values()]
        relation_confidences = [r.confidence for r in kg.relations]
        avg_confidence = np.mean(entity_confidences + relation_confidences) if (entity_confidences + relation_confidences) else 0
        
        # 实体类型分布
        entity_type_diversity = len(set([e.entity_type for e in kg.entities.values()])) / 10  # 假设最多10种类型
        
        # 关系类型分布
        relation_type_diversity = len(set([r.relation_type for r in kg.relations])) / 11  # 假设最多11种类型
        
        metrics = {
            "num_entities": num_entities,
            "num_relations": num_relations,
            "density": density,
            "avg_confidence": float(avg_confidence),
            "entity_type_diversity": entity_type_diversity,
            "relation_type_diversity": relation_type_diversity,
        }
        
        logger.info(f"Graph quality metrics: {metrics}")
        return metrics
    
    def compare_versions(
        self,
        causal_results: Dict[str, any],
        temporal_results: Dict[str, any]
    ) -> Dict[str, any]:
        """
        对比因果推断版本和时间序列版本
        
        Args:
            causal_results: 因果版本的评估结果
            temporal_results: 时序版本的评估结果
        """
        logger.info("Comparing causal vs temporal versions...")
        
        comparison = {
            "causal_version": causal_results,
            "temporal_version": temporal_results,
            "differences": {}
        }
        
        # 对比各项指标
        for key in ["overall_f1", "processing_time_seconds", "num_entities", "num_relations"]:
            if key in causal_results and key in temporal_results:
                causal_val = causal_results[key]
                temporal_val = temporal_results[key]
                diff = temporal_val - causal_val
                diff_pct = (diff / causal_val * 100) if causal_val != 0 else 0
                
                comparison["differences"][key] = {
                    "absolute_diff": diff,
                    "percentage_diff": diff_pct,
                    "better_version": "causal" if causal_val > temporal_val else "temporal"
                }
        
        logger.info(f"Comparison results: {comparison['differences']}")
        return comparison


class BenchmarkRunner:
    """
    Benchmark运行器
    支持在多个数据集上运行和评估两个版本
    """
    
    def __init__(self, evaluator: KGEvaluator):
        self.evaluator = evaluator
        self.results = []
    
    def run_benchmark(
        self,
        framework_causal,
        framework_temporal,
        benchmark_datasets: List[Dict],
        output_file: str = "benchmark_results.json"
    ):
        """
        运行benchmark
        
        Args:
            framework_causal: 因果推断框架实例
            framework_temporal: 时序分析框架实例
            benchmark_datasets: benchmark数据集
            output_file: 结果输出文件
        """
        logger.info(f"Running benchmark on {len(benchmark_datasets)} datasets")
        
        for i, dataset in enumerate(benchmark_datasets, 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"Dataset {i}/{len(benchmark_datasets)}: {dataset['name']}")
            logger.info(f"{'='*60}")
            
            query = dataset["query"]
            documents = dataset["documents"]
            gold_kg = dataset.get("gold_kg")  # 金标准图谱(如果有)
            
            # 运行因果版本
            logger.info("\n--- Running Causal Version ---")
            start_time = time.time()
            causal_kg = framework_causal.run(query, documents, max_agents=6)
            causal_time = time.time() - start_time
            
            # 运行时序版本
            logger.info("\n--- Running Temporal Version ---")
            start_time = time.time()
            temporal_kg = framework_temporal.run(query, documents, max_agents=6)
            temporal_time = time.time() - start_time
            
            # 评估
            result = {
                "dataset_name": dataset["name"],
                "query": query,
                "causal_version": {
                    "processing_time": causal_time,
                    "graph_quality": self.evaluator.evaluate_graph_quality(causal_kg),
                },
                "temporal_version": {
                    "processing_time": temporal_time,
                    "graph_quality": self.evaluator.evaluate_graph_quality(temporal_kg),
                }
            }
            
            # 如果有金标准,评估抽取质量
            if gold_kg:
                result["causal_version"]["extraction_quality"] = \
                    self.evaluator.evaluate_extraction_quality(causal_kg, gold_kg)
                result["temporal_version"]["extraction_quality"] = \
                    self.evaluator.evaluate_extraction_quality(temporal_kg, gold_kg)
            
            # 版本对比
            result["comparison"] = self.evaluator.compare_versions(
                result["causal_version"],
                result["temporal_version"]
            )
            
            self.results.append(result)
        
        # 保存结果
        self._save_results(output_file)
        
        # 生成总结报告
        self._generate_summary_report()
    
    def _save_results(self, output_file: str):
        """保存结果到JSON文件"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {output_file}")
    
    def _generate_summary_report(self):
        """生成总结报告"""
        logger.info("\n" + "=" * 60)
        logger.info("BENCHMARK SUMMARY REPORT")
        logger.info("=" * 60)
        
        # 平均指标
        causal_times = []
        temporal_times = []
        causal_f1s = []
        temporal_f1s = []
        
        for result in self.results:
            causal_times.append(result["causal_version"]["processing_time"])
            temporal_times.append(result["temporal_version"]["processing_time"])
            
            if "extraction_quality" in result["causal_version"]:
                causal_f1s.append(result["causal_version"]["extraction_quality"]["overall_f1"])
                temporal_f1s.append(result["temporal_version"]["extraction_quality"]["overall_f1"])
        
        logger.info(f"\nAverage Processing Time:")
        logger.info(f"  Causal Version: {np.mean(causal_times):.2f}s")
        logger.info(f"  Temporal Version: {np.mean(temporal_times):.2f}s")
        
        if causal_f1s and temporal_f1s:
            logger.info(f"\nAverage F1 Score:")
            logger.info(f"  Causal Version: {np.mean(causal_f1s):.4f}")
            logger.info(f"  Temporal Version: {np.mean(temporal_f1s):.4f}")
        
        logger.info("\n" + "=" * 60)


def create_sample_benchmark_datasets() -> List[Dict]:
    """创建示例benchmark数据集"""
    
    datasets = [
        {
            "name": "Diabetes-CVD-Causal",
            "query": "糖尿病与心血管疾病的因果关联机制",
            "documents": [
                {
                    "id": "doc1",
                    "text": "Type 2 diabetes causes cardiovascular disease through multiple mechanisms..."
                }
            ],
            "gold_kg": None  # 实际使用时应提供金标准
        },
        {
            "name": "Alzheimer-Temporal",
            "query": "阿尔茨海默病的疾病进展时间线",
            "documents": [
                {
                    "id": "doc1",
                    "text": "Alzheimer's disease progresses through several stages..."
                }
            ],
            "gold_kg": None
        }
    ]
    
    return datasets


if __name__ == "__main__":
    # 示例: 运行benchmark
    from dyna_agent_kg_causal import DynaAgentKG_Causal
    from dyna_agent_kg_temporal import DynaAgentKG_Temporal
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    # 初始化框架
    framework_causal = DynaAgentKG_Causal(
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    framework_temporal = DynaAgentKG_Temporal(
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    # 创建评估器和benchmark运行器
    evaluator = KGEvaluator()
    benchmark_runner = BenchmarkRunner(evaluator)
    
    # 准备benchmark数据集
    datasets = create_sample_benchmark_datasets()
    
    # 运行benchmark
    benchmark_runner.run_benchmark(
        framework_causal,
        framework_temporal,
        datasets,
        output_file="benchmark_results.json"
    )
