"""
DynaAgentKG Framework - Temporal Analysis Version
时间序列版本
"""
import os
import time
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from loguru import logger
from sentence_transformers import SentenceTransformer
import networkx as nx

from models import QueryIntent, AgentConfig, KnowledgeGraph, Relation, RelationType
from meta_agent import MetaAgent
from dynamic_agent import DynamicAgent
from fusion_agent import SharedMemoryPool, FusionAgent


class DynaAgentKG_Temporal:
    """
    DynaAgentKG框架 - 时间序列版本
    
    核心流程:
    1. Query理解与Agent规划 (Meta-Agent)
    2. 动态Agent并行执行时序知识抽取
    3. 共享记忆池协作
    4. Fusion Agent融合子图
    5. 构建时序知识图谱并分析演化模式
    """
    
    def __init__(
        self,
        openai_api_key: str,
        model: str = "gpt-4",
        embedding_model_name: str = "all-MiniLM-L6-v2"
    ):
        self.openai_api_key = openai_api_key
        self.model = model
        
        # 初始化组件
        self.meta_agent = MetaAgent(openai_api_key, model)
        self.shared_memory = SharedMemoryPool()
        self.fusion_agent = FusionAgent(openai_api_key, model=self.model, embedding_model=self.embedding_model)
        self.embedding_model = SentenceTransformer(embedding_model_name)
        
        logger.info("Initialized DynaAgentKG - Temporal Analysis Version")
    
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
            构建的时序知识图谱 (包含跨综述一致性加权)
        """
        logger.info(f"Starting DynaAgentKG-Temporal for query: {query}")
        start_time = time.time()
        
        # Phase 1: Query理解与Agent规划
        logger.info("=" * 60)
        logger.info("Phase 1: Query Understanding & Agent Planning")
        logger.info("=" * 60)
        
        query_intent = self.meta_agent.analyze_query(query, version="temporal")
        agent_configs = self.meta_agent.plan_agents(query_intent, version="temporal")
        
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
                model=self.model,
                embedding_model=self.embedding_model,
                query_context=query  # 传递query上下文
            )
            agents.append(agent)
            
            # 检索相关段落
            relevant_passages = agent.retrieve_relevant_passages(review_documents, top_k=5)
            
            # 知识抽取(带query上下文)
            subgraph = agent.extract_knowledge(relevant_passages, version="temporal")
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
        
        # Phase 4: 时序图谱分析
        logger.info("=" * 60)
        logger.info("Phase 4: Temporal Graph Analysis")
        logger.info("=" * 60)
        
        final_kg = self._analyze_temporal_patterns(final_kg)
        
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
    
    def _analyze_temporal_patterns(self, kg: KnowledgeGraph) -> KnowledgeGraph:
        """
        时序模式分析
        
        1. 构建时间轴
        2. 识别事件序列
        3. 分析疾病进展阶段
        4. 检测时序依赖关系
        5. 预测潜在演化路径
        """
        logger.info("Analyzing temporal patterns...")
        
        # 提取时序关系
        temporal_relations = [
            rel for rel in kg.relations
            if rel.relation_type in [
                RelationType.TEMPORAL_BEFORE,
                RelationType.TEMPORAL_AFTER
            ]
        ]
        
        logger.info(f"Found {len(temporal_relations)} temporal relations")
        
        # 构建时序图
        temporal_graph = nx.DiGraph()
        for rel in temporal_relations:
            temporal_graph.add_edge(
                rel.head_entity,
                rel.tail_entity,
                relation=rel.relation_type,
                confidence=rel.confidence,
                temporal_info=rel.temporal_info
            )
        
        # 识别事件序列
        event_sequences = self._extract_event_sequences(temporal_graph, kg)
        logger.info(f"Identified {len(event_sequences)} event sequences")
        
        # 分析疾病进展阶段
        progression_stages = self._identify_progression_stages(temporal_graph, kg)
        logger.info(f"Identified {len(progression_stages)} progression stages")
        
        # 检测关键时间点
        critical_timepoints = self._detect_critical_timepoints(temporal_relations)
        logger.info(f"Detected {len(critical_timepoints)} critical timepoints")
        
        # 推断时序传递关系 (A before B, B before C => A before C)
        inferred_temporal_relations = self._infer_temporal_transitivity(temporal_graph, kg)
        for rel in inferred_temporal_relations:
            kg.add_relation(rel)
        
        logger.info(f"Added {len(inferred_temporal_relations)} inferred temporal relations")
        
        # 保存分析结果到metadata
        kg.metadata["temporal_analysis"] = {
            "event_sequences": event_sequences,
            "progression_stages": progression_stages,
            "critical_timepoints": critical_timepoints,
            "timeline_length": len(temporal_graph.nodes())
        }
        
        return kg
    
    def _extract_event_sequences(
        self,
        temporal_graph: nx.DiGraph,
        kg: KnowledgeGraph
    ) -> List[List[str]]:
        """提取事件序列"""
        sequences = []
        
        # 找到所有路径(最长路径)
        if len(temporal_graph) > 0:
            try:
                # 拓扑排序(如果是DAG)
                sorted_nodes = list(nx.topological_sort(temporal_graph))
                
                # 从每个起始节点提取序列
                source_nodes = [n for n in temporal_graph.nodes() if temporal_graph.in_degree(n) == 0]
                
                for source in source_nodes:
                    # DFS找到所有从source开始的路径
                    paths = self._find_all_paths_dfs(temporal_graph, source)
                    sequences.extend(paths)
                
            except nx.NetworkXError:
                # 如果有环,使用简单的路径查找
                logger.warning("Temporal graph contains cycles")
                for node in temporal_graph.nodes():
                    simple_paths = list(nx.all_simple_paths(
                        temporal_graph,
                        node,
                        list(temporal_graph.nodes()),
                        cutoff=5
                    ))
                    sequences.extend(simple_paths)
        
        # 去重并按长度排序
        unique_sequences = []
        seen = set()
        for seq in sequences:
            seq_tuple = tuple(seq)
            if seq_tuple not in seen and len(seq) > 1:
                seen.add(seq_tuple)
                unique_sequences.append(seq)
        
        unique_sequences.sort(key=len, reverse=True)
        
        return unique_sequences[:10]  # 返回top 10最长序列
    
    def _find_all_paths_dfs(
        self,
        graph: nx.DiGraph,
        start: str,
        path: Optional[List[str]] = None
    ) -> List[List[str]]:
        """DFS查找所有路径"""
        if path is None:
            path = [start]
        
        paths = [path]
        
        for neighbor in graph.neighbors(start):
            if neighbor not in path:  # 避免环
                new_paths = self._find_all_paths_dfs(graph, neighbor, path + [neighbor])
                paths.extend(new_paths)
        
        return paths
    
    def _identify_progression_stages(
        self,
        temporal_graph: nx.DiGraph,
        kg: KnowledgeGraph
    ) -> List[Dict[str, any]]:
        """识别疾病进展阶段"""
        stages = []
        
        if len(temporal_graph) == 0:
            return stages
        
        # 使用社区检测算法识别阶段
        try:
            # 将有向图转为无向图进行社区检测
            undirected = temporal_graph.to_undirected()
            
            # 简单的连通组件分析
            components = list(nx.connected_components(undirected))
            
            for i, component in enumerate(components):
                # 分析每个组件的时序特征
                component_nodes = list(component)
                
                # 获取实体信息
                entities_info = []
                for node_id in component_nodes:
                    if node_id in kg.entities:
                        entity = kg.entities[node_id]
                        entities_info.append({
                            "name": entity.name,
                            "type": entity.entity_type
                        })
                
                stage = {
                    "stage_id": i + 1,
                    "entities": entities_info,
                    "size": len(component_nodes),
                    "description": f"Stage {i+1} with {len(component_nodes)} events"
                }
                stages.append(stage)
            
        except Exception as e:
            logger.warning(f"Failed to identify progression stages: {e}")
        
        return stages
    
    def _detect_critical_timepoints(
        self,
        temporal_relations: List[Relation]
    ) -> List[Dict[str, any]]:
        """检测关键时间点"""
        timepoints = []
        
        # 收集所有提到的时间信息
        for rel in temporal_relations:
            if rel.temporal_info:
                time_stamp = rel.temporal_info.get("time_stamp")
                if time_stamp and time_stamp != "null":
                    timepoints.append({
                        "time": time_stamp,
                        "event": f"{rel.head_entity} -> {rel.tail_entity}",
                        "confidence": rel.confidence
                    })
        
        # 去重并排序
        unique_timepoints = []
        seen_times = set()
        for tp in timepoints:
            if tp["time"] not in seen_times:
                seen_times.add(tp["time"])
                unique_timepoints.append(tp)
        
        return sorted(unique_timepoints, key=lambda x: x["time"])
    
    def _infer_temporal_transitivity(
        self,
        temporal_graph: nx.DiGraph,
        kg: KnowledgeGraph
    ) -> List[Relation]:
        """推断时序传递关系"""
        inferred_relations = []
        
        # 对于图中的每条路径,推断传递关系
        for node in temporal_graph.nodes():
            # 获取所有可达节点(距离>1)
            reachable = nx.descendants(temporal_graph, node)
            direct_neighbors = set(temporal_graph.neighbors(node))
            
            # 间接可达的节点
            indirect = reachable - direct_neighbors
            
            for target in indirect:
                # 检查是否存在路径
                if nx.has_path(temporal_graph, node, target):
                    # 找到最短路径
                    path = nx.shortest_path(temporal_graph, node, target)
                    
                    if len(path) > 2:  # 至少经过一个中间节点
                        # 计算置信度(路径上最小置信度 * 衰减因子)
                        min_confidence = 1.0
                        for i in range(len(path) - 1):
                            edge_data = temporal_graph.get_edge_data(path[i], path[i+1])
                            if edge_data and 'confidence' in edge_data:
                                min_confidence = min(min_confidence, edge_data['confidence'])
                        
                        # 创建推断关系
                        inferred_rel = Relation(
                            head_entity=node,
                            relation_type=RelationType.TEMPORAL_BEFORE,
                            tail_entity=target,
                            confidence=min_confidence * 0.7,  # 衰减因子
                            evidence=f"Inferred from path: {' -> '.join(path)}",
                            definition=f"Temporal sequence through {len(path)-2} intermediate events",
                            temporal_info={
                                "type": "transitive",
                                "path_length": len(path),
                                "intermediate_events": path[1:-1]
                            }
                        )
                        inferred_relations.append(inferred_rel)
        
        return inferred_relations
    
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
                        temporal_info: $temporal_info
                    }]->(t)
                    """,
                    head_id=relation.head_entity,
                    tail_id=relation.tail_entity,
                    rel_type=relation.relation_type,
                    confidence=relation.confidence,
                    evidence=relation.evidence,
                    temporal_info=str(relation.temporal_info)
                )
        
        driver.close()
        logger.info("Exported to Neo4j successfully")


def main():
    """示例运行"""
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    # 初始化框架
    framework = DynaAgentKG_Temporal(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4"
    )
    
    # 示例Query
    query = "阿尔茨海默病的进展阶段和疾病演化时间线"
    
    # 示例综述文档
    review_documents = [
        {
            "id": "doc1",
            "text": """
            Alzheimer's disease (AD) progresses through several distinct stages. Initially,
            patients experience mild cognitive impairment (MCI), characterized by memory lapses.
            This typically occurs 5-10 years before full AD diagnosis. As the disease progresses,
            amyloid-beta plaques accumulate in the brain, which occurs before the onset of
            clinical symptoms. Tau protein tangles develop after amyloid deposition, leading to
            neuronal death. In early-stage AD, patients show significant memory problems and
            confusion. This is followed by moderate AD, where language difficulties and behavior
            changes emerge. Finally, severe AD results in loss of communication ability and
            complete dependence on caregivers.
            """
        },
        {
            "id": "doc2",
            "text": """
            The temporal progression of AD biomarkers follows a specific sequence. First,
            decreased CSF amyloid-beta levels appear 15-20 years before symptom onset. This is
            followed by increased tau levels 10-15 years before diagnosis. Brain atrophy begins
            5-10 years prior to clinical manifestation. Cognitive decline accelerates after
            these biomarker changes become detectable. Recent studies show that inflammation
            markers like IL-6 and TNF-alpha increase during the MCI stage, before transitioning
            to full AD. Early intervention with lifestyle modifications during the MCI stage
            can delay progression to AD by 2-5 years.
            """
        }
    ]
    
    # 运行框架
    kg = framework.run(query, review_documents, max_agents=6)
    
    # 可选: 导出到Neo4j
    # framework.export_to_neo4j(
    #     kg,
    #     neo4j_uri="bolt://localhost:7687",
    #     neo4j_user="neo4j",
    #     neo4j_password="password"
    # )
    
    print("\n" + "=" * 60)
    print("Final Temporal Knowledge Graph Summary")
    print("=" * 60)
    print(f"Entities: {len(kg.entities)}")
    print(f"Relations: {len(kg.relations)}")
    print(f"Statistics: {kg.statistics}")
    
    if "temporal_analysis" in kg.metadata:
        print("\nTemporal Analysis:")
        print(f"  Event Sequences: {len(kg.metadata['temporal_analysis']['event_sequences'])}")
        print(f"  Progression Stages: {len(kg.metadata['temporal_analysis']['progression_stages'])}")
        print(f"  Critical Timepoints: {len(kg.metadata['temporal_analysis']['critical_timepoints'])}")


if __name__ == "__main__":
    main()
