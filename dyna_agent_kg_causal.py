"""
DynaAgentKG Framework - Causal Inference Version
因果推断版本
"""
import os
import time
from typing import List, Dict, Optional
from loguru import logger
from sentence_transformers import SentenceTransformer

from models import QueryIntent, AgentConfig, KnowledgeGraph
from meta_agent import MetaAgent
from dynamic_agent import DynamicAgent
from fusion_agent import SharedMemoryPool, FusionAgent
from typing import List, Dict
import re
from tqdm import tqdm
class DynaAgentKG_Causal:
    """
    DynaAgentKG框架 - 因果推断版本
    
    核心流程:
    1. Query理解与Agent规划 (Meta-Agent)
    2. 动态Agent并行执行知识抽取
    3. 共享记忆池协作
    4. Fusion Agent融合子图
    5. 构建最终因果知识图谱
    """
    
    def __init__(
        self,
        openai_api_key: str,
        open_ai_url:str,
        model: str = "gpt-4",
        embedding_model_name: str = "all-MiniLM-L6-v2"
    ):
        print("this is key",openai_api_key)
        self.openai_api_key = openai_api_key
        self.model = model
        self.open_ai_url = open_ai_url
        # 初始化组件
        self.meta_agent = MetaAgent(openai_api_key,open_ai_url, model)
        self.shared_memory = SharedMemoryPool()
        self.embedding_model = SentenceTransformer("./models/all-MiniLM-L6-v2", device="cuda")
        self.fusion_agent = FusionAgent(openai_api_key,open_ai_url,model,self.embedding_model)
        
        
        logger.info("Initialized DynaAgentKG - Causal Inference Version")
    
    def run(
        self,
        query: str,
        review_documents: List[Dict[str, str]],
        max_agents: int = 8
    ) -> KnowledgeGraph:
        """
        运行完整流程
        
        Args:
            query: 用户查询 (将作为上下文传递给所有Agent)
            review_documents: 综述文档列表 [{"id": "doc1", "text": "..."}]
            max_agents: 最大Agent数量
        
        Returns:
            构建的因果知识图谱 (包含跨综述一致性加权)
        """
        logger.info(f"Starting DynaAgentKG-Causal for query: {query}")
        start_time = time.time()
        
        # Phase 1: Query理解与Agent规划
        logger.info("=" * 60)
        logger.info("Phase 1: Query Understanding & Agent Planning")
        logger.info("=" * 60)
        
        query_intent = self.meta_agent.analyze_query(query, version="causal")
        agent_configs = self.meta_agent.plan_agents(query_intent, version="causal")
        
        # 限制Agent数量
        if len(agent_configs) > max_agents:
            logger.warning(f"Limiting agents from {len(agent_configs)} to {max_agents}")
            agent_configs = agent_configs[:max_agents]
        
        logger.info(f"Planned {len(agent_configs)} agents:")
        for i, config in enumerate(agent_configs, 1):
            logger.info(f"  {i}. {config.name} - {config.responsibility}")
        
        # Phase 2: 动态Agent并行执行
        logger.info("=" * 60)
        logger.info("Phase 2: Dynamic Agent Execution with Query Context")
        logger.info("=" * 60)
        
        subgraphs = []
        agents = []
        
        for config in agent_configs:
            agent = DynamicAgent(
                config=config,
                openai_api_key=self.openai_api_key,
                open_ai_url=self.open_ai_url,
                model=self.model,
                embedding_model=self.embedding_model,
                query_context=query  # 传递query上下文
            )
            agents.append(agent)
            
            # 检索相关段落
            relevant_passages = agent.retrieve_relevant_passages(review_documents, top_k=5)
            
            # 对相关段落进行分块：
            relevant_passages = self._chunk_passages(relevant_passages, chunk_size=1000)

            # 知识抽取(带query上下文)
            subgraph = agent.extract_knowledge(relevant_passages, version="causal")
            subgraphs.append(subgraph)
            
            # 写入共享记忆池
            for entity in subgraph.entities.values():
                self.shared_memory.write_entity(entity, config.agent_id)
            
            for relation in subgraph.relations:
                self.shared_memory.write_relation(relation, config.agent_id)
        
        # Phase 3: 协作融合与跨综述一致性加权
        logger.info("=" * 60)
        logger.info("Phase 3: Collaboration, Fusion & Cross-Review Weighting")
        logger.info("=" * 60)
        
        # 实体对齐
        entity_alignments = self.fusion_agent.align_entities(subgraphs)
        logger.info(f"Entity alignment: {len(entity_alignments)} canonical entities")
        
        # 冲突解决
        conflicts = self.shared_memory.get_conflicts()
        if conflicts:
            resolved_conflicts = self.fusion_agent.resolve_conflicts(conflicts, subgraphs)
            logger.info(f"Resolved {len(resolved_conflicts)} conflicts")
        
        # 合并子图(包含跨综述一致性加权)
        final_kg = self.fusion_agent.merge_subgraphs(subgraphs, entity_alignments)
        
        # Phase 4: 因果图谱优化
        logger.info("=" * 60)
        logger.info("Phase 4: Causal Graph Optimization")
        logger.info("=" * 60)
        
        final_kg = self._optimize_causal_graph(final_kg)
        
        # 保存query上下文到metadata
        final_kg.metadata["original_query"] = query
        
        # 统计信息
        elapsed_time = time.time() - start_time
        logger.info("=" * 60)
        logger.info("Completed!")
        logger.info(f"Time elapsed: {elapsed_time:.2f}s")
        logger.info(f"Statistics: {final_kg.statistics}")
        if "cross_review_stats" in final_kg.metadata:
            logger.info(f"Cross-review verification: {final_kg.metadata['cross_review_stats']}")
        logger.info("=" * 60)
        
        return final_kg
    


    def _chunk_passages(self,relevant_passages: List[Dict[str, str]],
                        chunk_size: int = 5000,
                        lookahead: int = 300) -> List[Dict[str, str]]:
        """
        极简分块：优先在“窗口末尾附近”的换行符('\n')处截断。
        - 每个输入: {"id": "...", "text": "..."}
        - 每个输出块仍是: {"id": 同一id, "text": 片段}
        - 不做花哨断句，只围绕回车切；若找不到回车，就硬切。

        参数:
        chunk_size: 目标块最大字符数（尽量不超过它）
        lookahead: 若窗口内找不到回车，向后再看这么多字符找一个回车；还找不到就硬切
        """
        out: List[Dict[str, str]] = []
        for item in relevant_passages:
            pid = item.get("id", "")
            text = item.get("text") or ""
            n = len(text)
            if n == 0:
                continue

            start = 0
            while start < n:
                end_limit = min(n, start + chunk_size)

                # 1) 在 [start, end_limit] 内找“最后一个回车”作切点（尽量靠后避免太小块）
                cut = text.rfind("\n", start, end_limit)

                # 2) 若窗口内没有回车，向后再看 lookahead 范围找“第一个回车”
                if cut == -1 and end_limit < n:
                    la_end = min(n, end_limit + lookahead)
                    next_nl = text.find("\n", end_limit, la_end)
                    if next_nl != -1:
                        cut = next_nl

                # 3) 仍没有就硬切
                if cut == -1:
                    cut = end_limit

                chunk = text[start:cut].strip()
                if chunk:
                    out.append({"id": pid, "text": chunk})

                # 下一段起点：跳过一个换行（如果正好切在换行），避免空块
                start = cut + 1 if cut < n and text[cut:cut+1] == "\n" else cut

            # 可选：把很小的尾块并到前一块（保持简单，这里不做并块）
        return out
    def _optimize_causal_graph(self, kg: KnowledgeGraph) -> KnowledgeGraph:
        """
        因果图谱优化
        
        1. 识别因果链
        2. 推断传递性因果关系
        3. 标注因果强度
        4. 检测因果循环(feedback loops)
        """
        logger.info("Optimizing causal graph structure...")
        
        # 构建因果关系索引
        causal_relations = {}
        for relation in kg.relations:
            if relation.relation_type in ["causes", "treats", "prevents", "regulates"]:
                key = (relation.head_entity, relation.tail_entity)
                causal_relations[key] = relation
        
        # 识别因果链 (A->B, B->C => A->C)
        inferred_relations = []
        for (head_a, tail_b), rel_ab in causal_relations.items():
            for (head_b, tail_c), rel_bc in causal_relations.items():
                if tail_b == head_b and head_a != tail_c:
                    # 发现因果链: A->B->C
                    # 可以推断 A 间接影响 C
                    logger.info(f"Causal chain found: {head_a} -> {tail_b} -> {tail_c}")
                    
                    # 创建推断关系(置信度降低)
                    from models import Relation, RelationType
                    inferred_rel = Relation(
                        head_entity=head_a,
                        relation_type=RelationType.CAUSAL_EFFECT,
                        tail_entity=tail_c,
                        confidence=min(rel_ab.confidence, rel_bc.confidence) * 0.7,
                        evidence=f"Inferred from chain: {rel_ab.evidence} ; {rel_bc.evidence}",
                        definition=f"Indirect causal effect through {tail_b}",
                        causal_info={
                            "type": "transitive",
                            "mediator": tail_b,
                            "strength": "weak"
                        }
                    )
                    inferred_relations.append(inferred_rel)
        
        # 添加推断关系到图谱
        for rel in inferred_relations:
            kg.add_relation(rel)
        
        logger.info(f"Added {len(inferred_relations)} inferred causal relations")
        
        # 检测因果循环
        cycles = self._detect_causal_cycles(kg)
        if cycles:
            logger.info(f"Detected {len(cycles)} potential causal cycles (feedback loops)")
            kg.metadata["causal_cycles"] = cycles
        
        return kg
    
    def _detect_causal_cycles(self, kg: KnowledgeGraph) -> List[List[str]]:
        """检测因果循环"""
        # 构建邻接表
        graph = {}
        for relation in kg.relations:
            if relation.relation_type in ["causes", "regulates"]:
                if relation.head_entity not in graph:
                    graph[relation.head_entity] = []
                graph[relation.head_entity].append(relation.tail_entity)
        
        # DFS检测环
        def dfs_cycle(node, visited, path):
            visited.add(node)
            path.append(node)
            
            if node in graph:
                for neighbor in graph[node]:
                    if neighbor in path:
                        # 发现环
                        cycle_start = path.index(neighbor)
                        return path[cycle_start:]
                    
                    if neighbor not in visited:
                        cycle = dfs_cycle(neighbor, visited, path)
                        if cycle:
                            return cycle
            
            path.pop()
            return None
        
        cycles = []
        visited = set()
        
        for node in graph:
            if node not in visited:
                cycle = dfs_cycle(node, visited, [])
                if cycle:
                    cycles.append(cycle)
        
        return cycles
    
    def export_to_neo4j(
        self,
        kg: KnowledgeGraph,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str
    ):
        """导出到Neo4j数据库"""
        from neo4j import GraphDatabase
        
        driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        
        with driver.session() as session:
            # 清空数据库
            session.run("MATCH (n) DETACH DELETE n")
            
            # 创建实体节点
            for entity in kg.entities.values():
                session.run(
                    """
                    CREATE (e:Entity {
                        id: $id,
                        name: $name,
                        type: $type,
                        definition: $definition,
                        confidence: $confidence
                    })
                    """,
                    id=entity.id,
                    name=entity.name,
                    type=entity.entity_type,
                    definition=entity.definition,
                    confidence=entity.confidence
                )
            
            # 创建关系
            for relation in kg.relations:
                session.run(
                    """
                    MATCH (h:Entity {id: $head_id})
                    MATCH (t:Entity {id: $tail_id})
                    CREATE (h)-[r:RELATION {
                        type: $rel_type,
                        confidence: $confidence,
                        evidence: $evidence,
                        causal_info: $causal_info
                    }]->(t)
                    """,
                    head_id=relation.head_entity,
                    tail_id=relation.tail_entity,
                    rel_type=relation.relation_type,
                    confidence=relation.confidence,
                    evidence=relation.evidence,
                    causal_info=str(relation.causal_info)
                )
        
        driver.close()
        logger.info("Exported to Neo4j successfully")


def main():
    """示例运行"""
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    # 初始化框架
    framework = DynaAgentKG_Causal(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4"
    )
    
    # 示例Query
    query = "糖尿病与心血管疾病的因果关联机制及潜在药物靶点"
    
    # 示例综述文档
    review_documents = [
        {
            "id": "doc1",
            "text": """
            Type 2 diabetes mellitus (T2DM) is a major risk factor for cardiovascular disease (CVD).
            The relationship is bidirectional - diabetes causes cardiovascular complications through
            multiple mechanisms including endothelial dysfunction, inflammation, and oxidative stress.
            Hyperglycemia leads to increased production of advanced glycation end products (AGEs),
            which promote atherosclerosis. Metformin treats diabetes by improving insulin sensitivity
            and may also have direct cardioprotective effects.
            """
        },
        {
            "id": "doc2",
            "text": """
            Insulin resistance in T2DM triggers a cascade of metabolic abnormalities. It causes
            dyslipidemia characterized by elevated triglycerides and low HDL cholesterol, which
            directly contributes to atherosclerotic plaque formation. The inflammation marker
            C-reactive protein (CRP) is elevated in diabetic patients and regulates vascular
            smooth muscle cell proliferation. SGLT2 inhibitors prevent cardiovascular events
            by reducing blood glucose and promoting natriuresis.
            """
        }
    ]
    
    # 运行框架
    kg = framework.run(query, review_documents, max_agents=6)
    
    # 可选: 导出到Neo4j
    framework.export_to_neo4j(
        kg,
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="mingming0.+"
    )
    
    print("\n" + "=" * 60)
    print("Final Knowledge Graph Summary")
    print("=" * 60)
    print(f"Entities: {len(kg.entities)}")
    print(f"Relations: {len(kg.relations)}")
    print(f"Statistics: {kg.statistics}")


if __name__ == "__main__":
    main()
