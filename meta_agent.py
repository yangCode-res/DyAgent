"""
Meta-Agent: Query理解与Agent规划层
"""
import json
from typing import List, Dict, Optional, Tuple
from openai import OpenAI
from loguru import logger

from models import (
    QueryIntent, AgentConfig, AgentTemplate, 
    EntityType, RelationType
)


class MetaAgent:
    """
    Meta-Agent负责:
    1. Query解构
    2. Agent需求规划
    3. 动态Prompt生成
    """
    
    def __init__(self, openai_api_key: str, open_ai_url:str, model: str = "gpt-4"):
        self.client = OpenAI(api_key=openai_api_key,base_url=open_ai_url)
        self.model = model
        self.agent_templates = self._initialize_templates()
        
    def _initialize_templates(self) -> Dict[str, AgentTemplate]:
        """初始化Agent模板库"""
        templates = {
            "entity_extractor": AgentTemplate(
                template_id="entity_extractor",
                name="Entity Extractor",
                description="Extract medical entities from review papers",
                prompt_template="""You are an expert medical entity extractor.
                Extract {entity_types} from the following text.
                Focus on: {focus_areas}
                Output as JSON with entity name, type, and context.""",
                tools=["BioBERT_NER", "UMLS_Linker"],
                output_schema={"entities": [{"name": "str", "type": "str", "context": "str"}]}
            ),

            "relation_extractor": AgentTemplate(
                template_id="relation_extractor",
                name="Relation Extractor",
                description="Extract relations between medical entities",
                prompt_template="""You are an expert in extracting medical relations.
                Extract {relation_types} between entities in the following text.
                Focus on: {focus_areas}
                Provide evidence sentences and confidence scores.""",
                tools=["BioBERT_RE", "Dependency_Parser"],
                output_schema={"relations": [{"head": "str", "relation": "str", "tail": "str", "evidence": "str"}]}
            ),

            "causal_extractor": AgentTemplate(
                template_id="causal_extractor",
                name="Causal Relation Extractor",
                description="Extract causal relationships and mechanisms",
                prompt_template="""You are an expert in causal inference in medicine.
                Extract causal relationships from the text focusing on:
                - Direct causation (A causes B)
                - Mechanisms (A → M → B)
                - Confounders and mediators
                Annotate with causal strength and direction.""",
                tools=["CausalBERT", "DAG_Builder"],
                output_schema={"causal_relations": [{"cause": "str", "effect": "str", "mechanism": "str"}]}
            ),

            "temporal_extractor": AgentTemplate(
                template_id="temporal_extractor",
                name="Temporal Information Extractor",
                description="Extract temporal information and sequences",
                prompt_template="""You are an expert in temporal information extraction.
                Extract temporal information including:
                - Event sequences
                - Time stamps
                - Disease progression timelines
                - Treatment duration
                Mark temporal relations (before, after, during).""",
                tools=["TemporalTagger", "TimeML_Parser"],
                output_schema={"temporal_info": [{"event": "str", "time": "str", "relation": "str"}]}
            ),

            "mechanism_extractor": AgentTemplate(
                template_id="mechanism_extractor",
                name="Mechanism Extractor",
                description="Extract biological mechanisms and pathways",
                prompt_template="""You are an expert in extracting biological mechanisms.
                Extract mechanisms including: {focus_areas}
                - Molecular pathways
                - Signal transduction
                - Metabolic processes
                Connect entities through mechanistic chains.""",
                tools=["PathwayExtractor", "MechanismNER"],
                output_schema={"mechanisms": [{"pathway": "str", "components": "list", "regulation": "str"}]}
            ),

            "alignment_agent": AgentTemplate(
                template_id="alignment_agent",
                name="Entity Alignment Agent",
                description="Align entities across different extractions",
                prompt_template="""You are an expert in entity alignment.
                Align the following entities considering:
                - Synonyms and abbreviations
                - UMLS codes
                - Context similarity
                Identify duplicates and merge them.""",
                tools=["BioBERT_Embeddings", "UMLS_API"],
                output_schema={"alignments": [{"entity_1": "str", "entity_2": "str", "similarity": "float"}]}
            ),

            "verification_agent": AgentTemplate(
                template_id="verification_agent",
                name="Knowledge Verification Agent",
                description="Verify and validate extracted knowledge",
                prompt_template="""You are an expert knowledge verifier.
                Verify the extracted knowledge against: {focus_areas}
                - Medical knowledge bases
                - Multiple sources consistency
                - Logical coherence
                Mark uncertain or conflicting information.""",
                tools=["UMLS_Validator", "PubMed_Search"],
                output_schema={"verification": [{"item": "str", "valid": "bool", "confidence": "float"}]}
            )
        }
        return templates
    
    def analyze_query(self, query: str, version: str = "causal") -> QueryIntent:
        """
        Query解构分析
        
        Args:
            query: 用户查询
            version: "causal" 或 "temporal"
        """
        logger.info(f"Analyzing query: {query}")
        
        if version == "causal":
            analysis_prompt = self._get_causal_analysis_prompt(query)
        else:
            analysis_prompt = self._get_temporal_analysis_prompt(query)
        
        response = self.client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are a medical query analysis expert."},
                {"role": "user", "content": analysis_prompt}
            ],
            temperature=0.3
        )
        print(response)
        result = json.loads(response.choices[0].message.content)
        
        query_intent = QueryIntent(
            core_entities=result.get("core_entities", []),
            target_relations=[RelationType(r) for r in result.get("target_relations", [])],
            knowledge_domains=result.get("knowledge_domains", []),
            reasoning_mode=result.get("reasoning_mode", "single_hop"),
            complexity_level=result.get("complexity_level", "medium"),
            temporal_scope=result.get("temporal_scope"),
            causal_requirements=result.get("causal_requirements", version == "causal")
        )
        
        logger.info(f"Query intent: {query_intent.dict()}")
        return query_intent
    
    def _get_causal_analysis_prompt(self, query: str) -> str:
        """生成因果推断版本的分析prompt"""
        return f"""
        Analyze the following medical query for causal inference purposes:
        Query: "{query}"

        Extract and return as JSON:
        1. core_entities: List of main medical entities (diseases, drugs, genes, etc.)
        2. target_relations: List of relation types needed (focus on causal: causes, treats, prevents, regulates)
        3. knowledge_domains: Domains of knowledge needed (pathology, pharmacology, genetics, etc.)
        4. reasoning_mode: Type of reasoning (causal_chain, multi_hop, etc.)
        5. complexity_level: simple/medium/complex based on:
        - simple: 1-2 entities, direct causation
        - medium: 3-5 entities, mechanisms involved
        - complex: 6+ entities, multi-hop causal chains
        6. causal_requirements: true (always for causal version)
        7. temporal_scope: null or time range if mentioned

        Return valid JSON only.
        """
    
    def _get_temporal_analysis_prompt(self, query: str) -> str:
                """生成时间序列版本的分析prompt"""
                return f"""
        Analyze the following medical query for temporal analysis purposes:
        Query: "{query}"

        Extract and return as JSON:
        1. core_entities: List of main medical entities
        2. target_relations: List of relation types (focus on temporal: temporal_before, temporal_after, progression)
        3. knowledge_domains: Domains of knowledge needed
        4. reasoning_mode: Type of reasoning (temporal, sequential, etc.)
        5. complexity_level: simple/medium/complex based on temporal complexity
        6. causal_requirements: false (not primary focus)
        7. temporal_scope: Time range, progression stages, or event sequences

        Return valid JSON only.
        """
    
    def plan_agents(self, query_intent: QueryIntent, version: str = "causal") -> List[AgentConfig]:
        """
        Agent需求规划
        
        根据query复杂度决定Agent数量和类型
        """
        logger.info(f"Planning agents for complexity: {query_intent.complexity_level}")
        
        agents = []
        
        # 基础Agent: 实体和关系提取
        agents.append(self._create_agent_config(
            template_id="entity_extractor",
            name=f"Entity Extractor",
            responsibility=f"Extract entities: {', '.join(query_intent.core_entities)}",
            entity_focus=[EntityType.DISEASE, EntityType.DRUG, EntityType.GENE, EntityType.PROTEIN],
            relation_focus=[],
            priority=1
        ))
        
        if version == "causal":
            agents.extend(self._plan_causal_agents(query_intent))
        else:
            agents.extend(self._plan_temporal_agents(query_intent))
        
        # 根据复杂度添加额外Agent
        if query_intent.complexity_level in ["medium", "complex"]:
            agents.append(self._create_agent_config(
                template_id="alignment_agent",
                name="Alignment Agent",
                responsibility="Align entities across extractions",
                entity_focus=list(EntityType),
                relation_focus=[],
                priority=3
            ))
        
        if query_intent.complexity_level == "complex":
            agents.append(self._create_agent_config(
                template_id="verification_agent",
                name="Verification Agent",
                responsibility="Verify extracted knowledge",
                entity_focus=list(EntityType),
                relation_focus=list(RelationType),
                priority=4
            ))
        
        logger.info(f"Planned {len(agents)} agents")
        return agents
    
    def _plan_causal_agents(self, query_intent: QueryIntent) -> List[AgentConfig]:
        """规划因果推断版本的Agent"""
        agents = []
        
        # 因果关系提取Agent
        agents.append(self._create_agent_config(
            template_id="causal_extractor",
            name="Causal Relation Extractor",
            responsibility="Extract causal relationships and mechanisms",
            entity_focus=[EntityType.DISEASE, EntityType.DRUG, EntityType.GENE],
            relation_focus=[RelationType.CAUSES, RelationType.TREATS, RelationType.PREVENTS],
            priority=2
        ))
        
        # 机制提取Agent
        if query_intent.complexity_level in ["medium", "complex"]:
            agents.append(self._create_agent_config(
                template_id="mechanism_extractor",
                name="Mechanism Extractor",
                responsibility="Extract biological mechanisms and pathways",
                entity_focus=[EntityType.PROTEIN, EntityType.PATHWAY, EntityType.GENE],
                relation_focus=[RelationType.REGULATES, RelationType.INTERACTS_WITH],
                priority=2
            ))
        
        return agents
    
    def _plan_temporal_agents(self, query_intent: QueryIntent) -> List[AgentConfig]:
        """规划时间序列版本的Agent"""
        agents = []
        
        # 时序信息提取Agent
        agents.append(self._create_agent_config(
            template_id="temporal_extractor",
            name="Temporal Information Extractor",
            responsibility="Extract temporal sequences and progressions",
            entity_focus=[EntityType.DISEASE, EntityType.SYMPTOM, EntityType.TREATMENT],
            relation_focus=[RelationType.TEMPORAL_BEFORE, RelationType.TEMPORAL_AFTER],
            priority=2
        ))
        
        # 关系提取Agent（补充）
        agents.append(self._create_agent_config(
            template_id="relation_extractor",
            name="General Relation Extractor",
            responsibility="Extract general medical relations",
            entity_focus=list(EntityType),
            relation_focus=list(RelationType),
            priority=2
        ))
        
        return agents
    
    def _create_agent_config(
        self,
        template_id: str,
        name: str,
        responsibility: str,
        entity_focus: List[EntityType],
        relation_focus: List[RelationType],
        priority: int
    ) -> AgentConfig:
        """创建Agent配置"""
        template = self.agent_templates[template_id]
        
        # 生成定制化prompt
        prompt = self.generate_prompt(
            template=template,
            entity_types=entity_focus,
            relation_types=relation_focus,
            responsibility=responsibility
        )
        
        return AgentConfig(
            template_id=template_id,
            name=name,
            responsibility=responsibility,
            entity_focus=entity_focus,
            relation_focus=relation_focus,
            prompt=prompt,
            tools=template.tools,
            priority=priority
        )
    
    def generate_prompt(
        self,
        template: AgentTemplate,
        entity_types: List[EntityType],
        relation_types: List[RelationType],
        responsibility: str
    ) -> str:
        """
        动态生成Agent的prompt
        """
        entity_types_str = ", ".join([et.value for et in entity_types]) if entity_types else "all types"
        relation_types_str = ", ".join([rt.value for rt in relation_types]) if relation_types else "all types"
        
        prompt = f"""
        {template.description}

        **Your Responsibility**: {responsibility}

        **Entity Types to Focus**: {entity_types_str}
        **Relation Types to Focus**: {relation_types_str}

        **Instructions**:
        {template.prompt_template.format(
            entity_types=entity_types_str,
            relation_types=relation_types_str,
            focus_areas=responsibility
        )}

        **Output Format**:
        Return JSON conforming to: {json.dumps(template.output_schema, indent=2)}

        **Quality Requirements**:
        - Provide confidence scores (0-1)
        - Include evidence sentences
        - Add UMLS codes when possible
        - Mark uncertain extractions
        """
        return prompt
