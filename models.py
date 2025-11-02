"""
Core data models for DynaAgentKG framework
核心数据模型定义
"""
from typing import List, Dict, Optional, Any, Union
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum


class EntityType(str, Enum):
    """实体类型"""
    DISEASE = "disease"
    DRUG = "drug"
    GENE = "gene"
    PROTEIN = "protein"
    PATHWAY = "pathway"
    SYMPTOM = "symptom"
    TREATMENT = "treatment"
    BIOMARKER = "biomarker"
    MECHANISM = "mechanism"
    OTHER = "other"


class RelationType(str, Enum):
    """关系类型"""
    TREATS = "treats"
    CAUSES = "causes"
    ASSOCIATED_WITH = "associated_with"
    REGULATES = "regulates"
    PREVENTS = "prevents"
    INTERACTS_WITH = "interacts_with"
    LOCATED_IN = "located_in"
    PART_OF = "part_of"
    TEMPORAL_BEFORE = "temporal_before"
    TEMPORAL_AFTER = "temporal_after"
    CAUSAL_EFFECT = "causal_effect"


class Entity(BaseModel):
    """实体定义"""
    id: str = Field(default_factory=lambda: f"entity_{datetime.now().timestamp()}")
    name: str
    entity_type: EntityType
    umls_code: Optional[str] = None
    definition: Optional[str] = None
    aliases: List[str] = Field(default_factory=list)
    context: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: Optional[str] = None
    source_documents: List[str] = Field(default_factory=list)  # 新增：来源文档列表
    source_count: int = Field(default=1)  # 新增：跨综述验证次数
    query_relevance: Optional[float] = None  # 新增：与query的相关度
    extraction_time: datetime = Field(default_factory=datetime.now)
    agent_id: Optional[str] = None
    
    class Config:
        use_enum_values = True


class Relation(BaseModel):
    """关系定义"""
    id: str = Field(default_factory=lambda: f"relation_{datetime.now().timestamp()}")
    head_entity: str  # entity id
    relation_type: RelationType
    tail_entity: str  # entity id
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence: Optional[str] = None
    evidence_list: List[str] = Field(default_factory=list)  # 新增：多个证据句子
    pmid: Optional[str] = None
    sentence_id: Optional[int] = None
    definition: Optional[str] = None
    temporal_info: Optional[Dict[str, Any]] = None
    causal_info: Optional[Dict[str, Any]] = None
    source_documents: List[str] = Field(default_factory=list)  # 新增：来源文档列表
    source_count: int = Field(default=1)  # 新增：跨综述验证次数
    query_relevance: Optional[float] = None  # 新增：与query的相关度
    agent_id: Optional[str] = None
    extraction_time: datetime = Field(default_factory=datetime.now)
    
    class Config:
        use_enum_values = True


class Triple(BaseModel):
    """三元组（实体-关系-实体）"""
    head: Entity
    relation: Relation
    tail: Entity
    
    def to_dict(self) -> Dict:
        return {
            "head": self.head.dict(),
            "relation": self.relation.dict(),
            "tail": self.tail.dict()
        }


class QueryIntent(BaseModel):
    """Query意图分析结果"""
    core_entities: List[str]
    target_relations: List[RelationType]
    knowledge_domains: List[str]
    reasoning_mode: str  # "single_hop", "multi_hop", "causal_chain", "temporal"
    complexity_level: str  # "simple", "medium", "complex"
    temporal_scope: Optional[Dict[str, Any]] = None
    causal_requirements: bool = False
    
    class Config:
        use_enum_values = True


class AgentTemplate(BaseModel):
    """Agent模板定义"""
    template_id: str
    name: str
    description: str
    prompt_template: str
    tools: List[str]
    entity_types: List[EntityType] = Field(default_factory=list)
    relation_types: List[RelationType] = Field(default_factory=list)
    output_schema: Dict[str, Any]
    
    class Config:
        use_enum_values = True


class AgentConfig(BaseModel):
    """动态生成的Agent配置"""
    agent_id: str = Field(default_factory=lambda: f"agent_{datetime.now().timestamp()}")
    template_id: str
    name: str
    responsibility: str
    entity_focus: List[EntityType]
    relation_focus: List[RelationType]
    prompt: str
    tools: List[str]
    priority: int = 1
    
    class Config:
        use_enum_values = True


class SubGraph(BaseModel):
    """Agent局部子图"""
    agent_id: str
    entities: Dict[str, Entity] = Field(default_factory=dict)
    relations: List[Relation] = Field(default_factory=list)
    source_document_id: Optional[str] = None  # 新增：来源文档ID
    query_context: Optional[str] = None  # 新增：用户query上下文
    metadata: Dict[str, Any] = Field(default_factory=dict)
    creation_time: datetime = Field(default_factory=datetime.now)


class KnowledgeGraph(BaseModel):
    """最终知识图谱"""
    entities: Dict[str, Entity] = Field(default_factory=dict)
    relations: List[Relation] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    statistics: Optional[Dict[str, Any]] = None
    
    def add_entity(self, entity: Entity):
        """添加实体"""
        self.entities[entity.id] = entity
    
    def add_relation(self, relation: Relation):
        """添加关系"""
        self.relations.append(relation)
    
    def merge_subgraph(self, subgraph: SubGraph):
        """合并子图"""
        for entity_id, entity in subgraph.entities.items():
            if entity_id not in self.entities:
                self.entities[entity_id] = entity
        
        for relation in subgraph.relations:
            self.relations.append(relation)
    
    def get_statistics(self) -> Dict[str, Any]:
        """计算图统计信息"""
        return {
            "num_entities": len(self.entities),
            "num_relations": len(self.relations),
            "entity_types": self._count_entity_types(),
            "relation_types": self._count_relation_types(),
            "avg_confidence": self._avg_confidence(),
        }
    
    def _count_entity_types(self) -> Dict[str, int]:
        """统计实体类型"""
        counts = {}
        for entity in self.entities.values():
            entity_type = entity.entity_type
            counts[entity_type] = counts.get(entity_type, 0) + 1
        return counts
    
    def _count_relation_types(self) -> Dict[str, int]:
        """统计关系类型"""
        counts = {}
        for relation in self.relations:
            rel_type = relation.relation_type
            counts[rel_type] = counts.get(rel_type, 0) + 1
        return counts
    
    def _avg_confidence(self) -> float:
        """计算平均置信度"""
        if not self.entities and not self.relations:
            return 0.0
        
        entity_confidences = [e.confidence for e in self.entities.values()]
        relation_confidences = [r.confidence for r in self.relations]
        
        all_confidences = entity_confidences + relation_confidences
        return sum(all_confidences) / len(all_confidences) if all_confidences else 0.0


class AgentMessage(BaseModel):
    """Agent间通信消息"""
    from_agent: str
    to_agent: Optional[str] = None  # None表示广播
    message_type: str  # "query", "update", "conflict", "verification"
    content: Dict[str, Any]
    timestamp: datetime = Field(default_factory=datetime.now)


class ConflictRecord(BaseModel):
    """冲突记录"""
    conflict_id: str = Field(default_factory=lambda: f"conflict_{datetime.now().timestamp()}")
    entity_or_relation_id: str
    agent_1: str
    agent_2: str
    conflict_type: str  # "entity_duplicate", "relation_contradiction"
    details: Dict[str, Any]
    resolution: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.now)
