"""
Dynamic Agent Executor: 动态Agent执行层
"""
import json
import re
from typing import List, Dict, Optional, Tuple
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import numpy as np
from loguru import logger
from tqdm import tqdm
from models import (
    AgentConfig, Entity, Relation, Triple, SubGraph,
    EntityType, RelationType
)


class DynamicAgent:
    """
    动态生成的Agent实例
    负责:
    1. 文献检索
    2. 知识抽取 (EDC: Extract-Define-Canonicalize)
    3. 局部子图构建
    """
    
    def __init__(
        self,
        config: AgentConfig,
        openai_api_key: str,
        open_ai_url:str,
        model: str = "gpt-4",
        embedding_model: Optional[SentenceTransformer] = None,
        query_context: Optional[str] = None  # 新增：query上下文
    ):
        self.config = config
        self.client = OpenAI(api_key=openai_api_key,base_url=open_ai_url)
        self.model = model  # 保存模型名称
        self.embedding_model = embedding_model or SentenceTransformer('all-MiniLM-L6-v2')
        self.query_context = query_context  # 保存query上下文
        self.subgraph = SubGraph(
            agent_id=config.agent_id,
            query_context=query_context  # 传递到子图
        )
        
        logger.info(f"Initialized Agent: {config.name} (ID: {config.agent_id})")
        if query_context:
            logger.info(f"Query context: {query_context[:100]}...")
    
    def retrieve_relevant_passages(
        self,
        documents: List[Dict[str, str]],
        top_k: int = 5
    ) -> List[Dict[str, str]]:
        """
        文献检索: 从综述文档中检索相关段落
        
        Args:
            documents: 文档列表 [{"id": "doc1", "text": "..."}]
            top_k: 返回top k个相关段落

            1.复杂度
            2.对于Agent




        """
        logger.info(f"[{self.config.agent_id}] Retrieving relevant passages")
        
        # 使用Agent职责作为查询
        query = self.config.responsibility
        query_embedding = self.embedding_model.encode(query)
        
        # 计算相似度
        similarities = []
        for doc in documents:
            doc_embedding = self.embedding_model.encode(doc["text"])
            similarity = np.dot(query_embedding, doc_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
            )
            similarities.append((doc, similarity))
        
        # 排序并返回top k
        similarities.sort(key=lambda x: x[1], reverse=True)
        relevant_docs = [doc for doc, sim in similarities[:top_k]]
        
        logger.info(f"[{self.config.agent_id}] Retrieved {len(relevant_docs)} passages")
        return relevant_docs
    
    def extract_knowledge(
        self,
        passages: List[Dict[str, str]],
        version: str = "causal"
    ) -> SubGraph:
        """
        知识抽取: EDC三阶段流程
        
        Args:
            passages: 相关文献段落
            version: "causal" 或 "temporal"
        """
        logger.info(f"[{self.config.agent_id}] Starting knowledge extraction")
        
        for passage in tqdm(passages):
            # Phase 1: Extract
            raw_triples = self._extract_triples(passage["text"], version)
            
            # Phase 2: Define
            defined_triples = self._define_entities_relations(raw_triples)
            
            # Phase 3: Canonicalize
            canonical_triples = self._canonicalize(defined_triples)
            
            # 添加到子图
            for triple in canonical_triples:
                self._add_to_subgraph(triple, passage)
        
        logger.info(
            f"[{self.config.agent_id}] Extracted "
            f"{len(self.subgraph.entities)} entities, "
            f"{len(self.subgraph.relations)} relations"
        )
        
        return self.subgraph
    
    def _extract_triples(self, text: str, version: str) -> List[Dict]:
        """Phase 1: Extract - 原始三元组抽取"""
        
        if version == "causal":
            extraction_prompt = self._get_causal_extraction_prompt(text)
        else:
            extraction_prompt = self._get_temporal_extraction_prompt(text)
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.config.prompt},
                {"role": "user", "content": extraction_prompt}
            ],
            temperature=0.3
        )
        
        # 提取返回内容并清理可能的 Markdown 代码块标记
        content = response.choices[0].message.content.strip()
        
        # 如果有 ```json ... ``` 包裹，先去掉
        if content.startswith("```"):
            # 去掉首尾的 ```json 或 ``` 标记
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            content = "\n".join(lines).strip()
        
        # 若返回为空，记录日志并返回空列表
        if not content:
            logger.warning(f"[{self.agent_id}] LLM returned empty content for triple extraction")
            return []
        
        try:
            result = json.loads(content)
            print(result)
            print(result.get("triples", []))
            print("="*100)
            return result.get("triples", [])
        except json.JSONDecodeError as e:
            logger.error(f"[{self.agent_id}] JSON parse error: {e}\nContent: {content[:200]}")
            return []

    
    def _get_causal_extraction_prompt(self, text: str) -> str:
        """因果推断版本的抽取prompt"""
        query_context_text = ""
        if self.query_context:
            query_context_text = f"""
            **USER QUERY CONTEXT**: {self.query_context}
            (Focus on information most relevant to answering this query)
        """
        
        return f"""
        {query_context_text}
        Extract medical knowledge triples from the following text with focus on CAUSAL relationships:
        STRICT FORMAT:  matching the schema below. No code fences, no markdown, no text before/after, no comments, no extra fields. If nothing is found, return {{"triples":[]}}.

        Text: {text}

        For each triple, identify:
        1. Head entity (cause or independent variable)
        2. Causal relation (causes, treats, prevents, regulates, etc.)
        3. Tail entity (effect or dependent variable)
        4. Causal mechanism (if mentioned)
        5. Causal strength (strong/moderate/weak)
        6. Confounders or mediators (if any)
        7. Evidence sentence
        8. Relevance to the user query (0-1 score)

        Return as JSON:
        {{
            "triples": [
                {{
                    "head": "entity name",
                    "head_type": "disease/drug/gene/etc",
                    "relation": "causes/treats/prevents/regulates",
                    "tail": "entity name",
                    "tail_type": "disease/drug/gene/etc",
                    "evidence": "exact sentence from text",
                    "confidence": 0.8,
                    "query_relevance": 0.9,
                    "causal_info": {{
                        "mechanism": "description",
                        "strength": "strong/moderate/weak",
                        "mediators": ["mediator1"],
                        "confounders": ["confounder1"]
                    }}
                }}
            ]
        }}
        """
    
    def _get_temporal_extraction_prompt(self, text: str) -> str:
        """时间序列版本的抽取prompt"""
        query_context_text = ""
        if self.query_context:
            query_context_text = f"""
            **USER QUERY CONTEXT**: {self.query_context}
            (Focus on information most relevant to answering this query)
            """
        
        return f"""
        {query_context_text}
        Extract medical knowledge triples from the following text with focus on TEMPORAL relationships:

        Text: {text}

        For each triple, identify:
        1. Head entity (earlier event/state)
        2. Temporal relation (temporal_before, temporal_after, during, etc.)
        3. Tail entity (later event/state)
        4. Temporal information (duration, sequence, progression)
        5. Time stamps or relative time
        6. Evidence sentence
        7. Relevance to the user query (0-1 score)

        Return as JSON:
        {{
            "triples": [
                {{
                    "head": "entity name",
                    "head_type": "disease/symptom/treatment/etc",
                    "relation": "temporal_before/temporal_after/during",
                    "tail": "entity name",
                    "tail_type": "disease/symptom/treatment/etc",
                    "evidence": "exact sentence from text",
                    "confidence": 0.8,
                    "query_relevance": 0.9,
                    "temporal_info": {{
                        "time_stamp": "specific time or null",
                        "duration": "duration if mentioned",
                        "sequence_order": 1,
                        "progression_stage": "early/middle/late"
                    }}
                }}
            ]
        }}
        """
    
    def _define_entities_relations(self, raw_triples: List[Dict]) -> List[Dict]:
        """Phase 2: Define - 定义实体和关系的语义"""
        
        defined_triples = []
        
        for triple in raw_triples:
            # 为实体生成定义
            head_definition = self._generate_entity_definition(
                triple["head"],
                triple["head_type"]
            )
            tail_definition = self._generate_entity_definition(
                triple["tail"],
                triple["tail_type"]
            )
            
            # 为关系生成定义
            relation_definition = self._generate_relation_definition(
                triple["head"],
                triple["relation"],
                triple["tail"]
            )
            
            triple_with_definitions = triple.copy()
            triple_with_definitions.update({
                "head_definition": head_definition,
                "tail_definition": tail_definition,
                "relation_definition": relation_definition
            })
            
            defined_triples.append(triple_with_definitions)
        
        return defined_triples
    
    def _generate_entity_definition(self, entity_name: str, entity_type: str) -> str:
        '''
        请给定一个医学实体名（entity_name）和它的类型（entity_type），写一个简洁的医学定义，只返回1–2 句话，不要多余内容。
        '''
        """生成实体定义"""
        prompt = f"""
        Provide a concise medical definition for:
        Entity: {entity_name}
        Type: {entity_type}

        Return only the definition (1-2 sentences).
        """
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=100
        )
        
        return response.choices[0].message.content.strip()
    
    def _generate_relation_definition(self, head: str, relation: str, tail: str) -> str:
        """生成关系定义
        把一个知识图谱三元组（head --[relation]--> tail）交给模型，请它用医学语境解释这个关系，且只用一句话返回
        """
        prompt = f"""
        Explain the relationship in medical context:
        {head} --[{relation}]--> {tail}

        Provide a brief explanation (1 sentence).
        """
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=80
        )
        
        return response.choices[0].message.content.strip()
    
    def _canonicalize(self, defined_triples: List[Dict]) -> List[Dict]:
        """Phase 3: Canonicalize - 标准化到医学本体"""
        
        canonical_triples = []
        
        for triple in defined_triples:
            # 简化版: 标准化实体名称和类型
            canonical_triple = {
                "head": self._normalize_entity_name(triple["head"]),
                "head_type": self._map_to_entity_type(triple["head_type"]),
                "relation": self._map_to_relation_type(triple["relation"]),
                "tail": self._normalize_entity_name(triple["tail"]),
                "tail_type": self._map_to_entity_type(triple["tail_type"]),
                "head_definition": triple["head_definition"],
                "tail_definition": triple["tail_definition"],
                "relation_definition": triple["relation_definition"],
                "evidence": triple["evidence"],
                "confidence": triple["confidence"],
                "temporal_info": triple.get("temporal_info"),
                "causal_info": triple.get("causal_info")
            }
            
            canonical_triples.append(canonical_triple)
        
        return canonical_triples
    
    def _normalize_entity_name(self, name: str) -> str:
        """标准化实体名称"""
        # 简化版: 去除多余空格,转小写
        normalized = re.sub(r'\s+', ' ', name.strip()).lower()
        return normalized
    
    def _map_to_entity_type(self, type_str: str) -> EntityType:
        """映射到标准实体类型"""
        type_mapping = {
            "disease": EntityType.DISEASE,
            "drug": EntityType.DRUG,
            "gene": EntityType.GENE,
            "protein": EntityType.PROTEIN,
            "pathway": EntityType.PATHWAY,
            "symptom": EntityType.SYMPTOM,
            "treatment": EntityType.TREATMENT,
            "biomarker": EntityType.BIOMARKER,
            "mechanism": EntityType.MECHANISM
        }
        return type_mapping.get(type_str.lower(), EntityType.OTHER)
    
    def _map_to_relation_type(self, rel_str: str) -> RelationType:
        """映射到标准关系类型"""
        relation_mapping = {
            "treats": RelationType.TREATS,
            "causes": RelationType.CAUSES,
            "associated_with": RelationType.ASSOCIATED_WITH,
            "regulates": RelationType.REGULATES,
            "prevents": RelationType.PREVENTS,
            "interacts_with": RelationType.INTERACTS_WITH,
            "temporal_before": RelationType.TEMPORAL_BEFORE,
            "temporal_after": RelationType.TEMPORAL_AFTER,
            "causal_effect": RelationType.CAUSAL_EFFECT
        }
        return relation_mapping.get(rel_str.lower(), RelationType.ASSOCIATED_WITH)
    
    def _add_to_subgraph(self, triple: Dict, passage: Dict):
        """添加三元组到子图"""
        # 创建头实体
        head_entity = Entity(
            name=triple["head"],
            entity_type=triple["head_type"],
            definition=triple["head_definition"],
            confidence=triple["confidence"],
            source=passage.get("id"),
            source_documents=[passage.get("id")] if passage.get("id") else [],
            query_relevance=triple.get("query_relevance"),  # 保存query相关度
            agent_id=self.config.agent_id
        )
        
        # 创建尾实体
        tail_entity = Entity(
            name=triple["tail"],
            entity_type=triple["tail_type"],
            definition=triple["tail_definition"],
            confidence=triple["confidence"],
            source=passage.get("id"),
            source_documents=[passage.get("id")] if passage.get("id") else [],
            query_relevance=triple.get("query_relevance"),  # 保存query相关度
            agent_id=self.config.agent_id
        )
        
        # 添加实体到子图
        self.subgraph.entities[head_entity.id] = head_entity
        self.subgraph.entities[tail_entity.id] = tail_entity
        
        # 保存来源文档到子图
        if passage.get("id"):
            self.subgraph.source_document_id = passage.get("id")
        
        # 创建关系
        relation = Relation(
            head_entity=head_entity.id,
            relation_type=triple["relation"],
            tail_entity=tail_entity.id,
            confidence=triple["confidence"],
            evidence=triple["evidence"],
            evidence_list=[triple["evidence"]],  # 初始化证据列表
            definition=triple["relation_definition"],
            temporal_info=triple.get("temporal_info"),
            causal_info=triple.get("causal_info"),
            source_documents=[passage.get("id")] if passage.get("id") else [],
            query_relevance=triple.get("query_relevance"),  # 保存query相关度
            agent_id=self.config.agent_id
        )
        
        # 添加关系到子图
        self.subgraph.relations.append(relation)
    
    def get_subgraph(self) -> SubGraph:
        """获取Agent的局部子图"""
        return self.subgraph
