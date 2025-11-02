"""
Complete Usage Example
完整使用示例
"""
import os
import json
from dotenv import load_dotenv
from loguru import logger

from dyna_agent_kg_causal import DynaAgentKG_Causal
from dyna_agent_kg_temporal import DynaAgentKG_Temporal
from evaluation import KGEvaluator
from dotenv import load_dotenv, find_dotenv
# 全局模型配置
MODEL_NAME = "deepseek-chat"  # 修改这里来切换模型，如 "gpt-3.5-turbo"
from pathlib import Path
from typing import List, Dict, Union

def build_review_documents(md_paths: List[Union[str, Path]]) -> List[Dict[str, str]]:
    """
    把一组 Markdown 文件路径转换为：
    [
      {"id": "PMID_12345678", "text": "<md content>"},
      ...
    ]
    规则：
      - id = 文件名（去掉扩展名），如 PMID_12345678.md -> PMID_12345678
      - text = 文件 UTF-8 文本（忽略解码错误），去首尾空白
      - 不存在/不是文件的路径将被跳过
    """
    review_documents: List[Dict[str, str]] = []
    for p in md_paths:
        path = Path(p)
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        review_documents.append({"id": path.stem, "text": text})
    return review_documents

def example_causal_inference():
    """示例1: 因果推断版本"""
    logger.info("\n" + "="*80)
    logger.info("Example 1: Causal Inference Version")
    logger.info("="*80 + "\n")
    load_dotenv(find_dotenv(usecwd=True), override=True)

    api_key = os.getenv("OPENAI_API_KEY")
    # 初始化框架    
    framework = DynaAgentKG_Causal(
        openai_api_key=api_key,
        open_ai_url=os.getenv("OPENAI_API_BASE_URL"),
        model=MODEL_NAME,
    )
    
    # 查询
    query = "Causal mechanisms linking diabetes and cardiovascular disease and potential therapeutic targets"
    md_paths = [
    "./markdown/PMC11851694.md",
    "./markdown/PMC11806630.md",
]
    # review_documents = build_review_documents(md_paths)
    # print(review_documents)
    # 模拟综述文档
    review_documents = [
        {
            "id": "PMID_12345678",
            "text": """
            Type 2 diabetes mellitus (T2DM) is a major risk factor for cardiovascular disease (CVD).
            The causal relationship between diabetes and CVD is well-established through multiple pathways.
            
            Hyperglycemia causes endothelial dysfunction by increasing oxidative stress. This directly
            leads to atherosclerosis development. Advanced glycation end products (AGEs) accumulate in
            diabetic patients and cause vascular inflammation, which promotes plaque formation.
            
            Insulin resistance, a hallmark of T2DM, causes dyslipidemia characterized by elevated
            triglycerides and low HDL cholesterol. This lipid abnormality directly contributes to
            atherosclerotic cardiovascular disease (ASCVD).
            
            C-reactive protein (CRP), an inflammation marker, is elevated in T2DM patients. CRP
            regulates vascular smooth muscle cell proliferation and migration, contributing to
            vascular remodeling.
            
            Metformin treats diabetes by improving insulin sensitivity through AMPK activation.
            It may also prevent cardiovascular events through anti-inflammatory effects. SGLT2
            inhibitors prevent heart failure by promoting natriuresis and reducing cardiac preload.
            
            Potential drug targets include: GLP-1 receptor for glucose control and cardioprotection,
            PCSK9 for lipid management, and IL-6 pathway for inflammation reduction.
            """
        },
        {
            "id": "PMID_87654321",
            "text": """
            The molecular mechanisms linking diabetes to cardiovascular complications involve
            multiple interconnected pathways. Chronic hyperglycemia causes mitochondrial
            dysfunction in endothelial cells, leading to increased production of reactive
            oxygen species (ROS). ROS directly damages vascular endothelium and promotes
            inflammatory responses.
            
            Diabetic dyslipidemia is characterized by increased small dense LDL particles that
            are highly atherogenic. These particles penetrate the arterial wall more easily and
            become oxidized, triggering macrophage activation. Macrophage foam cell formation
            is a key step in atherosclerotic plaque development.
            
            The renin-angiotensin-aldosterone system (RAAS) is hyperactivated in diabetes.
            Angiotensin II causes vasoconstriction and promotes cardiac hypertrophy, contributing
            to heart failure development. ACE inhibitors and ARBs prevent these effects and reduce
            cardiovascular mortality in diabetic patients.
            
            Recent evidence suggests that NLRP3 inflammasome activation in diabetes causes
            chronic inflammation. This pathway regulates IL-1β and IL-18 secretion, which
            promote atherosclerosis. Canakinumab, an IL-1β inhibitor, prevents cardiovascular
            events, suggesting this as a therapeutic target.
            """
        }
    ]
    
    # 运行框架
    logger.info(f"Query: {query}\n")
    kg = framework.run(query, review_documents, max_agents=6)
    
    # 输出结果
    logger.info("\n" + "="*80)
    logger.info("Results Summary")
    logger.info("="*80)
    logger.info(f"Entities extracted: {len(kg.entities)}")
    logger.info(f"Relations extracted: {len(kg.relations)}")
    logger.info(f"Graph statistics: {json.dumps(kg.statistics, indent=2)}")
    
    # 展示部分抽取结果
    logger.info("\nSample Entities:")
    for i, (entity_id, entity) in enumerate(list(kg.entities.items())[:5]):
        logger.info(f"  {i+1}. {entity.name} ({entity.entity_type}) - Confidence: {entity.confidence:.2f}")
    
    logger.info("\nSample Causal Relations:")
    causal_rels = [r for r in kg.relations if r.relation_type in ["causes", "treats", "prevents"]]
    for i, rel in enumerate(causal_rels[:5]):
        head_name = kg.entities[rel.head_entity].name if rel.head_entity in kg.entities else "Unknown"
        tail_name = kg.entities[rel.tail_entity].name if rel.tail_entity in kg.entities else "Unknown"
        logger.info(f"  {i+1}. {head_name} --[{rel.relation_type}]--> {tail_name}")
        logger.info(f"     Evidence: {rel.evidence[:100]}...")
    
    # 检查因果链
    if "causal_cycles" in kg.metadata:
        logger.info(f"\nCausal Feedback Loops Detected: {len(kg.metadata['causal_cycles'])}")
    framework.export_to_neo4j(
        kg,
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="mingming0.+"
    )
    return kg


def example_temporal_analysis():
    """示例2: 时间序列版本"""
    logger.info("\n" + "="*80)
    logger.info("Example 2: Temporal Analysis Version")
    logger.info("="*80 + "\n")
    
    # 初始化框架
    framework = DynaAgentKG_Temporal(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        model=MODEL_NAME
    )
    
    # 查询
    query = "阿尔茨海默病的疾病进展阶段和演化时间线"
    
    # 模拟综述文档
    review_documents = [
        {
            "id": "PMID_11111111",
            "text": """
            Alzheimer's disease (AD) follows a well-characterized temporal progression through
            multiple stages. The preclinical phase begins 15-20 years before symptom onset, marked
            by amyloid-beta accumulation in the brain. This silent phase occurs before any cognitive
            symptoms appear.
            
            After amyloid deposition, tau protein pathology develops. Neurofibrillary tangles form
            5-10 years after initial amyloid accumulation. This temporal sequence is consistent
            across patients: amyloid precedes tau pathology.
            
            Mild Cognitive Impairment (MCI) represents the transitional stage between normal aging
            and dementia. MCI typically emerges 3-5 years before AD diagnosis. During MCI, patients
            experience memory problems but maintain independence in daily activities.
            
            The progression from MCI to mild AD occurs over 2-4 years on average. In early-stage AD,
            patients show significant memory impairment and confusion. This stage lasts 2-4 years.
            
            Moderate AD follows, characterized by increased confusion, language difficulties, and
            behavioral changes. This stage persists for 2-10 years. Finally, severe AD results in
            complete loss of communication ability and total dependence, lasting 1-3 years.
            """
        },
        {
            "id": "PMID_22222222",
            "text": """
            Biomarker changes in AD follow a specific temporal sequence that can be detected before
            clinical symptoms. The first detectable change is decreased cerebrospinal fluid (CSF)
            amyloid-beta 42 levels, occurring 15-20 years before diagnosis.
            
            Following CSF changes, brain amyloid PET imaging becomes positive 10-15 years before
            symptom onset. After amyloid positivity, tau PET imaging shows abnormalities in the
            temporal lobes 5-10 years prior to clinical manifestation.
            
            Structural brain changes occur next in the temporal sequence. Hippocampal atrophy
            becomes detectable on MRI approximately 5-7 years before AD diagnosis. This atrophy
            accelerates as the disease progresses.
            
            Cognitive decline follows a characteristic trajectory. Episodic memory decline is the
            first cognitive domain affected, beginning 3-5 years before diagnosis. Executive function
            and language abilities decline later, typically 1-2 years before diagnosis.
            
            Inflammatory markers show temporal patterns as well. Microglial activation, measured by
            TSPO-PET, increases during the MCI stage. Pro-inflammatory cytokines like IL-6 and TNF-alpha
            rise in parallel with cognitive decline.
            
            Recent longitudinal studies suggest that early intervention during the MCI stage can delay
            progression to AD dementia by 2-5 years. Lifestyle modifications and cognitive training
            implemented before severe pathology develops show the greatest benefit.
            """
        }
    ]
    
    # 运行框架
    logger.info(f"Query: {query}\n")
    kg = framework.run(query, review_documents, max_agents=6)
    
    # 输出结果
    logger.info("\n" + "="*80)
    logger.info("Results Summary")
    logger.info("="*80)
    logger.info(f"Entities extracted: {len(kg.entities)}")
    logger.info(f"Relations extracted: {len(kg.relations)}")
    logger.info(f"Graph statistics: {json.dumps(kg.statistics, indent=2)}")
    
    # 时序分析结果
    if "temporal_analysis" in kg.metadata:
        temporal_info = kg.metadata["temporal_analysis"]
        logger.info("\nTemporal Analysis Results:")
        logger.info(f"  Event Sequences Found: {len(temporal_info['event_sequences'])}")
        logger.info(f"  Progression Stages: {len(temporal_info['progression_stages'])}")
        logger.info(f"  Critical Timepoints: {len(temporal_info['critical_timepoints'])}")
        
        # 展示事件序列
        if temporal_info['event_sequences']:
            logger.info("\nTop Event Sequences:")
            for i, sequence in enumerate(temporal_info['event_sequences'][:3], 1):
                sequence_names = []
                for entity_id in sequence:
                    if entity_id in kg.entities:
                        sequence_names.append(kg.entities[entity_id].name)
                logger.info(f"  {i}. {' -> '.join(sequence_names)}")
    
    # 展示时序关系
    logger.info("\nSample Temporal Relations:")
    temporal_rels = [r for r in kg.relations if r.relation_type in ["temporal_before", "temporal_after"]]
    for i, rel in enumerate(temporal_rels[:5]):
        head_name = kg.entities[rel.head_entity].name if rel.head_entity in kg.entities else "Unknown"
        tail_name = kg.entities[rel.tail_entity].name if rel.tail_entity in kg.entities else "Unknown"
        logger.info(f"  {i+1}. {head_name} --[{rel.relation_type}]--> {tail_name}")
        if rel.temporal_info:
            logger.info(f"     Temporal info: {rel.temporal_info}")
    framework.export_to_neo4j(
        kg,
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="mingming0.+"
    )
    return kg


def example_comparison():
    """示例3: 版本对比"""
    logger.info("\n" + "="*80)
    logger.info("Example 3: Comparing Both Versions")
    logger.info("="*80 + "\n")
    
    # 运行两个版本
    causal_kg = example_causal_inference()
    temporal_kg = example_temporal_analysis()
    
    # 评估和对比
    evaluator = KGEvaluator()
    
    # 评估图谱质量
    causal_quality = evaluator.evaluate_graph_quality(causal_kg)
    temporal_quality = evaluator.evaluate_graph_quality(temporal_kg)
    
    # 对比
    logger.info("\n" + "="*80)
    logger.info("Version Comparison")
    logger.info("="*80)
    logger.info("\nCausal Version Quality:")
    logger.info(json.dumps(causal_quality, indent=2))
    logger.info("\nTemporal Version Quality:")
    logger.info(json.dumps(temporal_quality, indent=2))
    
    # 比较密度
    logger.info("\nKey Differences:")
    logger.info(f"  Graph Density: Causal={causal_quality['density']:.2f}, Temporal={temporal_quality['density']:.2f}")
    logger.info(f"  Avg Confidence: Causal={causal_quality['avg_confidence']:.2f}, Temporal={temporal_quality['avg_confidence']:.2f}")


def main():
    """主函数"""
    # 加载环境变量
    load_dotenv()
    
    # 配置日志
    logger.add("dyna_agent_kg.log", rotation="10 MB")
    
    # 检查API密钥
    if not os.getenv("OPENAI_API_KEY"):
        logger.error("Please set OPENAI_API_KEY in .env file")
        return
    
    logger.info(f"Using model: {MODEL_NAME}")
    logger.info("DynaAgentKG Framework - Usage Examples")
    logger.info("="*80 + "\n")
    example_causal_inference()
        
        # 示例2: 时间序列
        # example_temporal_analysis()
        
        # 示例3: 版本对比
        # example_comparison()
        
    logger.info("\n" + "="*80)
    logger.info("All examples completed successfully!")
    logger.info("="*80)
    # 运行示例
    # try:
        # 示例1: 因果推断
        
        
    # except Exception as e:
    #     logger.error(f"Error occurred: {e}", exc_info=True)


if __name__ == "__main__":
    main()
