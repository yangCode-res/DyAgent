"""
Shared Memory Pool & Fusion Agent: 协作融合与图谱集成层
"""
import json
from typing import List, Dict, Optional, Set, Tuple
from collections import defaultdict
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from loguru import logger

from models import (
    SubGraph, KnowledgeGraph, Entity, Relation,
    AgentMessage, ConflictRecord
)


class SharedMemoryPool:
    """
    共享记忆池
    支持所有Agent的知识共享和协作
    """
    
    def __init__(self):
        self.entities: Dict[str, Entity] = {}
        self.relations: List[Relation] = []
        self.messages: List[AgentMessage] = []
        self.conflicts: List[ConflictRecord] = []
        self.subscriptions: Dict[str, Set[str]] = defaultdict(set)  # entity_id -> agent_ids
        
        logger.info("Initialized Shared Memory Pool")
    
    def write_entity(self, entity: Entity, agent_id: str):
        """Agent写入实体"""
        if entity.id in self.entities:
            # 检测冲突
            existing = self.entities[entity.id]
            if existing.name != entity.name or existing.entity_type != entity.entity_type:
                conflict = ConflictRecord(
                    entity_or_relation_id=entity.id,
                    agent_1=existing.agent_id,
                    agent_2=agent_id,
                    conflict_type="entity_duplicate",
                    details={
                        "existing": existing.dict(),
                        "new": entity.dict()
                    }
                )
                self.conflicts.append(conflict)
                logger.warning(f"Entity conflict detected: {entity.name}")
        
        self.entities[entity.id] = entity
        
        # 通知订阅者
        self._notify_subscribers(entity.id, agent_id)
    
    def write_relation(self, relation: Relation, agent_id: str):
        """Agent写入关系"""
        self.relations.append(relation)
    
    def query_entities(self, entity_type: Optional[str] = None) -> List[Entity]:
        """查询实体"""
        if entity_type:
            return [e for e in self.entities.values() if e.entity_type == entity_type]
        return list(self.entities.values())
    
    def query_relations(
        self,
        head_entity: Optional[str] = None,
        relation_type: Optional[str] = None
    ) -> List[Relation]:
        """查询关系"""
        results = self.relations
        
        if head_entity:
            results = [r for r in results if r.head_entity == head_entity]
        
        if relation_type:
            results = [r for r in results if r.relation_type == relation_type]
        
        return results
    
    def subscribe(self, entity_id: str, agent_id: str):
        """Agent订阅实体更新"""
        self.subscriptions[entity_id].add(agent_id)
    
    def _notify_subscribers(self, entity_id: str, updater_agent_id: str):
        """通知订阅者"""
        if entity_id in self.subscriptions:
            for agent_id in self.subscriptions[entity_id]:
                if agent_id != updater_agent_id:
                    message = AgentMessage(
                        from_agent=updater_agent_id,
                        to_agent=agent_id,
                        message_type="update",
                        content={"entity_id": entity_id}
                    )
                    self.messages.append(message)
    
    def get_conflicts(self) -> List[ConflictRecord]:
        """获取所有冲突"""
        return self.conflicts
    
    def clear(self):
        """清空记忆池"""
        self.entities.clear()
        self.relations.clear()
        self.messages.clear()
        self.conflicts.clear()
        self.subscriptions.clear()


class FusionAgent:
    """
    Fusion Agent
    负责:
    1. 跨Agent实体对齐
    2. 关系冲突解决
    3. 图谱合并与优化
    """
    
    def __init__(
        self,
        openai_api_key: str,
        open_ai_url:str,
        model: str = "gpt-4",
        embedding_model: Optional[SentenceTransformer] = None

    ):
        self.client = OpenAI(api_key=openai_api_key,base_url=open_ai_url)
        self.model = model  # 保存模型名称
        self.embedding_model = embedding_model or SentenceTransformer('all-MiniLM-L6-v2')
        
        logger.info("Initialized Fusion Agent")
    
    def align_entities(self, subgraphs: List[SubGraph]) -> Dict[str, List[str]]:
        """
        跨Agent实体对齐
        
        Returns:
            对齐映射: {canonical_id: [entity_id1, entity_id2, ...]}
        """
        logger.info("Starting entity alignment")
        
        # 收集所有实体
        all_entities: Dict[str, Entity] = {}
        for subgraph in subgraphs:
            all_entities.update(subgraph.entities)
        
        # 计算实体嵌入
        entity_embeddings = {}
        for entity_id, entity in all_entities.items():
            # 使用实体名称和定义生成嵌入
            text = f"{entity.name} {entity.definition or ''}"
            embedding = self.embedding_model.encode(text)
            entity_embeddings[entity_id] = embedding
        
        # 实体对齐 - 使用相似度阈值
        alignment_threshold = 0.85
        aligned_groups: Dict[str, List[str]] = {}
        processed = set()
        
        entity_ids = list(all_entities.keys())
        for i, entity_id_1 in enumerate(entity_ids):
            if entity_id_1 in processed:
                continue
            
            group = [entity_id_1]
            processed.add(entity_id_1)
            
            for entity_id_2 in entity_ids[i+1:]:
                if entity_id_2 in processed:
                    continue
                
                # 计算相似度
                similarity = self._compute_similarity(
                    entity_embeddings[entity_id_1],
                    entity_embeddings[entity_id_2]
                )
                
                # 检查是否为同一实体
                if similarity > alignment_threshold:
                    entity_1 = all_entities[entity_id_1]
                    entity_2 = all_entities[entity_id_2]
                    
                    if self._is_same_entity(entity_1, entity_2):
                        group.append(entity_id_2)
                        processed.add(entity_id_2)
            
            # 使用第一个实体作为canonical
            aligned_groups[entity_id_1] = group
        
        logger.info(f"Aligned entities into {len(aligned_groups)} groups")
        return aligned_groups
    
    def _compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """计算余弦相似度"""
        return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    
    def _is_same_entity(self, entity1: Entity, entity2: Entity) -> bool:
        """判断是否为同一实体"""
        # 名称相似
        name_similar = (
            entity1.name.lower() == entity2.name.lower() or
            entity1.name.lower() in entity2.aliases or
            entity2.name.lower() in entity1.aliases
        )
        
        # 类型相同
        type_same = entity1.entity_type == entity2.entity_type
        
        # UMLS代码相同(如果有)
        umls_same = (
            entity1.umls_code and
            entity2.umls_code and
            entity1.umls_code == entity2.umls_code
        )
        
        return (name_similar and type_same) or umls_same
    
    def resolve_conflicts(
        self,
        conflicts: List[ConflictRecord],
        subgraphs: List[SubGraph]
    ) -> List[ConflictRecord]:
        """
        解决关系冲突
        
        策略:
        1. 置信度差异<0.2: 取平均
        2. 置信度差异>0.2: LLM辩论
        3. 完全矛盾: 保留两者并标注
        """
        logger.info(f"Resolving {len(conflicts)} conflicts")
        
        resolved_conflicts = []
        
        for conflict in conflicts:
            if conflict.conflict_type == "entity_duplicate":
                resolution = self._resolve_entity_conflict(conflict, subgraphs)
            else:
                resolution = self._resolve_relation_conflict(conflict, subgraphs)
            
            conflict.resolution = resolution
            resolved_conflicts.append(conflict)
        
        return resolved_conflicts
    
    def _resolve_entity_conflict(
        self,
        conflict: ConflictRecord,
        subgraphs: List[SubGraph]
    ) -> str:
        """解决实体冲突"""
        entity_1 = conflict.details["existing"]
        entity_2 = conflict.details["new"]
        
        conf_diff = abs(entity_1["confidence"] - entity_2["confidence"])
        
        if conf_diff < 0.2:
            # 合并并取平均置信度
            return f"merged with avg confidence: {(entity_1['confidence'] + entity_2['confidence']) / 2:.2f}"
        else:
            # 保留高置信度的
            if entity_1["confidence"] > entity_2["confidence"]:
                return f"kept entity from {conflict.agent_1} (higher confidence)"
            else:
                return f"kept entity from {conflict.agent_2} (higher confidence)"
    
    def _resolve_relation_conflict(
        self,
        conflict: ConflictRecord,
        subgraphs: List[SubGraph]
    ) -> str:
        """解决关系冲突"""
        # 使用LLM辩论机制
        prompt = f"""
Two agents extracted different information about the same relationship:

Agent 1 ({conflict.agent_1}):
{json.dumps(conflict.details.get("relation_1", {}), indent=2)}

Agent 2 ({conflict.agent_2}):
{json.dumps(conflict.details.get("relation_2", {}), indent=2)}

Analyze the conflict and provide a resolution:
1. If both are correct but describe different aspects, explain how to integrate
2. If one is more accurate, identify which and why
3. If they are contradictory, explain the contradiction

Return as JSON:
{{
    "resolution_type": "integrate/choose_one/mark_conflicting",
    "explanation": "...",
    "recommended_action": "..."
}}
"""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        
        try:
            result = json.loads(response.choices[0].message.content)
            return result.get("recommended_action", "manual review needed")
        except:
            return "LLM resolution failed, manual review needed"
    
    def merge_subgraphs(
        self,
        subgraphs: List[SubGraph],
        entity_alignments: Dict[str, List[str]]
    ) -> KnowledgeGraph:
        """
        合并所有子图为统一知识图谱
        
        新增功能：跨综述一致性加权
        - 统计每个实体/关系出现在多少个不同文档中
        - 根据source_count调整置信度
        """
        logger.info("Merging subgraphs into unified KG with cross-review weighting")
        
        kg = KnowledgeGraph()
        
        # 创建实体ID映射 (aligned -> canonical)
        entity_id_mapping: Dict[str, str] = {}
        for canonical_id, aligned_ids in entity_alignments.items():
            for aligned_id in aligned_ids:
                entity_id_mapping[aligned_id] = canonical_id
        
        # 合并实体并统计来源文档
        canonical_entities: Dict[str, Entity] = {}
        entity_source_docs: Dict[str, Set[str]] = {}  # 记录每个实体的来源文档
        
        for subgraph in subgraphs:
            for entity_id, entity in subgraph.entities.items():
                canonical_id = entity_id_mapping.get(entity_id, entity_id)
                
                # 收集来源文档
                if canonical_id not in entity_source_docs:
                    entity_source_docs[canonical_id] = set()
                entity_source_docs[canonical_id].update(entity.source_documents)
                
                if canonical_id not in canonical_entities:
                    canonical_entities[canonical_id] = entity
                else:
                    # 合并实体信息
                    existing = canonical_entities[canonical_id]
                    canonical_entities[canonical_id] = self._merge_entities(existing, entity)
        
        # 应用跨综述一致性加权到实体
        for canonical_id, entity in canonical_entities.items():
            source_docs = entity_source_docs.get(canonical_id, set())
            entity.source_documents = list(source_docs)
            entity.source_count = len(source_docs)
            
            # 跨综述一致性加权：出现在多个文档中的实体获得更高置信度
            # 公式: confidence_final = confidence_base * (1 + α * log(source_count))
            # α = 0.3 (调节参数)
            if entity.source_count > 1:
                import math
                boost_factor = 1 + 0.3 * math.log(entity.source_count)
                entity.confidence = min(1.0, entity.confidence * boost_factor)
                logger.debug(
                    f"Entity '{entity.name}' verified in {entity.source_count} reviews, "
                    f"confidence boosted by {boost_factor:.2f}x to {entity.confidence:.3f}"
                )
            
            kg.add_entity(entity)
        
        # 合并关系并统计来源文档
        relation_signature_map: Dict[Tuple, List[Relation]] = {}  # (head, type, tail) -> relations
        
        for subgraph in subgraphs:
            for relation in subgraph.relations:
                # 映射到canonical IDs
                canonical_head = entity_id_mapping.get(relation.head_entity, relation.head_entity)
                canonical_tail = entity_id_mapping.get(relation.tail_entity, relation.tail_entity)
                
                relation.head_entity = canonical_head
                relation.tail_entity = canonical_tail
                
                # 使用signature分组相同的关系
                signature = (canonical_head, relation.relation_type, canonical_tail)
                
                if signature not in relation_signature_map:
                    relation_signature_map[signature] = []
                relation_signature_map[signature].append(relation)
        
        # 应用跨综述一致性加权到关系
        for signature, relations in relation_signature_map.items():
            # 收集所有来源文档
            all_source_docs = set()
            all_evidence = []
            total_confidence = 0
            query_relevances = []
            
            for rel in relations:
                all_source_docs.update(rel.source_documents)
                if rel.evidence:
                    all_evidence.append(rel.evidence)
                total_confidence += rel.confidence
                if rel.query_relevance:
                    query_relevances.append(rel.query_relevance)
            
            # 创建合并后的关系
            merged_relation = relations[0]  # 以第一个为基础
            merged_relation.source_documents = list(all_source_docs)
            merged_relation.source_count = len(all_source_docs)
            merged_relation.evidence_list = all_evidence
            merged_relation.evidence = all_evidence[0] if all_evidence else None
            
            # 平均置信度
            base_confidence = total_confidence / len(relations)
            
            # 跨综述一致性加权：出现在多个文档中的关系获得更高置信度
            if merged_relation.source_count > 1:
                import math
                boost_factor = 1 + 0.3 * math.log(merged_relation.source_count)
                merged_relation.confidence = min(1.0, base_confidence * boost_factor)
                logger.info(
                    f"Relation '{signature[0][:30]}--{signature[1]}--{signature[2][:30]}' "
                    f"verified in {merged_relation.source_count} reviews, "
                    f"confidence boosted from {base_confidence:.3f} to {merged_relation.confidence:.3f}"
                )
            else:
                merged_relation.confidence = base_confidence
            
            # 平均query相关度
            if query_relevances:
                merged_relation.query_relevance = sum(query_relevances) / len(query_relevances)
            
            kg.add_relation(merged_relation)
        
        # 图简化
        kg = self._simplify_graph(kg)
        
        # 计算统计信息
        kg.statistics = kg.get_statistics()
        
        # 添加跨综述验证统计
        multi_source_entities = sum(1 for e in kg.entities.values() if e.source_count > 1)
        multi_source_relations = sum(1 for r in kg.relations if r.source_count > 1)
        
        kg.metadata["cross_review_stats"] = {
            "multi_source_entities": multi_source_entities,
            "multi_source_relations": multi_source_relations,
            "avg_entity_source_count": sum(e.source_count for e in kg.entities.values()) / len(kg.entities) if kg.entities else 0,
            "avg_relation_source_count": sum(r.source_count for r in kg.relations) / len(kg.relations) if kg.relations else 0
        }
        
        logger.info(
            f"Final KG: {kg.statistics['num_entities']} entities, "
            f"{kg.statistics['num_relations']} relations"
        )
        logger.info(
            f"Cross-review verification: {multi_source_entities} entities and "
            f"{multi_source_relations} relations verified across multiple reviews"
        )
        
        return kg
    
    def _merge_entities(self, entity1: Entity, entity2: Entity) -> Entity:
        """合并两个实体的信息"""
        # 保留置信度更高的基础信息
        base = entity1 if entity1.confidence >= entity2.confidence else entity2
        
        # 合并别名
        all_aliases = list(set(entity1.aliases + entity2.aliases + [entity1.name, entity2.name]))
        base.aliases = [a for a in all_aliases if a != base.name]
        
        # 取平均置信度
        base.confidence = (entity1.confidence + entity2.confidence) / 2
        
        # 合并定义(选择更长的)
        if entity1.definition and entity2.definition:
            base.definition = entity1.definition if len(entity1.definition) > len(entity2.definition) else entity2.definition
        
        return base
    
    def _simplify_graph(self, kg: KnowledgeGraph) -> KnowledgeGraph:
        """图简化: 删除冗余边、合并等价关系"""
        
        # 删除重复关系
        unique_relations = []
        seen = set()
        
        for relation in kg.relations:
            key = (relation.head_entity, relation.relation_type, relation.tail_entity)
            if key not in seen:
                seen.add(key)
                unique_relations.append(relation)
            else:
                # 如果有重复,保留置信度更高的
                for i, existing in enumerate(unique_relations):
                    existing_key = (existing.head_entity, existing.relation_type, existing.tail_entity)
                    if existing_key == key:
                        if relation.confidence > existing.confidence:
                            unique_relations[i] = relation
                        break
        
        kg.relations = unique_relations
        
        logger.info(f"Simplified graph: removed {len(kg.relations) - len(unique_relations)} redundant relations")
        
        return kg
