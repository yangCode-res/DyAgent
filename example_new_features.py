"""
完整示例：展示跨综述一致性加权和Query上下文融入功能
"""
import os
from dotenv import load_dotenv
from loguru import logger

from dyna_agent_kg_causal import DynaAgentKG_Causal
from dyna_agent_kg_temporal import DynaAgentKG_Temporal


def example_cross_review_weighting():
    """
    示例：跨综述一致性加权
    
    演示如何通过多篇综述验证来提升知识置信度
    """
    logger.info("\n" + "="*80)
    logger.info("示例: 跨综述一致性加权")
    logger.info("="*80 + "\n")
    
    # 初始化框架
    framework = DynaAgentKG_Causal(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4"
    )
    
    # 用户query
    query = "糖尿病与心血管疾病的因果关联机制"
    
    # 准备多篇综述文档（注意每个都有唯一ID）
    review_documents = [
        {
            "id": "Review_Nature_2023",  # 文档1
            "text": """
            Type 2 diabetes mellitus (T2DM) is a well-established causal risk factor 
            for cardiovascular disease (CVD). Multiple mechanisms link diabetes to 
            cardiovascular complications:

            1. Hyperglycemia causes endothelial dysfunction through oxidative stress
            2. Advanced glycation end products (AGEs) accumulate and cause vascular inflammation
            3. Insulin resistance causes dyslipidemia (high triglycerides, low HDL)
            4. C-reactive protein (CRP) is elevated and regulates vascular remodeling

            Treatment options include:
            - Metformin treats diabetes and may prevent CVD through AMPK activation
            - SGLT2 inhibitors prevent heart failure by promoting natriuresis
            - GLP-1 agonists provide both glucose control and cardioprotection
            """
        },
        {
            "id": "Review_Lancet_2024",  # 文档2（部分内容重叠）
            "text": """
            Diabetes is a major cause of cardiovascular disease. The causal pathways include:

            Hyperglycemia leads to endothelial dysfunction - this is a key early event.
            Advanced glycation end products (AGEs) form and trigger inflammatory responses
            in the vascular wall, promoting atherosclerosis.

            Diabetic dyslipidemia, characterized by elevated triglycerides, is caused by
            insulin resistance. This lipid abnormality directly contributes to coronary
            artery disease.

            Recent evidence shows that NLRP3 inflammasome activation causes chronic
            inflammation in diabetes, which regulates IL-1β secretion and promotes
            atherosclerotic plaque formation.

            Metformin improves insulin sensitivity and has cardioprotective effects.
            """
        },
        {
            "id": "Review_NEJM_2024",  # 文档3（进一步验证和补充）
            "text": """
            The link between type 2 diabetes and cardiovascular disease is well-documented.
            Key causal mechanisms include:

            1. Chronic hyperglycemia causes mitochondrial dysfunction in endothelial cells,
               leading to increased ROS production and endothelial damage.

            2. AGEs bind to RAGE receptors on vascular cells, causing inflammatory
               signaling and promoting atherosclerotic plaque development.

            3. Insulin resistance triggers dyslipidemia with increased small dense LDL
               particles that are highly atherogenic.

            4. The RAAS system is hyperactivated - Angiotensin II causes vasoconstriction
               and promotes cardiac hypertrophy.

            Therapeutic interventions:
            - Metformin (first-line) improves insulin sensitivity and reduces CV events
            - ACE inhibitors prevent cardiovascular complications by blocking RAAS
            - Statins treat dyslipidemia and stabilize atherosclerotic plaques
            """
        }
    ]
    
    # 运行框架
    logger.info(f"处理 {len(review_documents)} 篇综述文档...\n")
    kg = framework.run(query, review_documents, max_agents=5)
    
    # ============ 分析跨综述验证结果 ============
    logger.info("\n" + "="*80)
    logger.info("跨综述验证分析")
    logger.info("="*80 + "\n")
    
    # 统计多源验证的知识
    cross_review_stats = kg.metadata.get("cross_review_stats", {})
    logger.info("📊 总体统计:")
    logger.info(f"  - 多源验证实体数: {cross_review_stats.get('multi_source_entities', 0)}")
    logger.info(f"  - 多源验证关系数: {cross_review_stats.get('multi_source_relations', 0)}")
    logger.info(f"  - 平均实体来源数: {cross_review_stats.get('avg_entity_source_count', 0):.2f}")
    logger.info(f"  - 平均关系来源数: {cross_review_stats.get('avg_relation_source_count', 0):.2f}\n")
    
    # 展示高置信度实体
    verified_entities = sorted(
        [e for e in kg.entities.values() if e.source_count > 1],
        key=lambda x: (x.source_count, x.confidence),
        reverse=True
    )
    
    logger.info("✅ 被多篇综述验证的实体 (Top 5):")
    for i, entity in enumerate(verified_entities[:5], 1):
        logger.info(f"\n{i}. {entity.name}")
        logger.info(f"   类型: {entity.entity_type}")
        logger.info(f"   置信度: {entity.confidence:.3f}")
        logger.info(f"   验证次数: {entity.source_count} 篇综述")
        logger.info(f"   来源: {', '.join(entity.source_documents)}")
        if entity.query_relevance:
            logger.info(f"   Query相关度: {entity.query_relevance:.2f}")
    
    # 展示高置信度关系
    verified_relations = sorted(
        [r for r in kg.relations if r.source_count > 1],
        key=lambda x: (x.source_count, x.confidence),
        reverse=True
    )
    
    logger.info("\n\n✅ 被多篇综述验证的因果关系 (Top 5):")
    for i, rel in enumerate(verified_relations[:5], 1):
        head_name = kg.entities[rel.head_entity].name if rel.head_entity in kg.entities else "Unknown"
        tail_name = kg.entities[rel.tail_entity].name if rel.tail_entity in kg.entities else "Unknown"
        
        logger.info(f"\n{i}. {head_name} --[{rel.relation_type}]--> {tail_name}")
        logger.info(f"   置信度: {rel.confidence:.3f}")
        logger.info(f"   验证次数: {rel.source_count} 篇综述")
        logger.info(f"   来源: {', '.join(rel.source_documents)}")
        if rel.query_relevance:
            logger.info(f"   Query相关度: {rel.query_relevance:.2f}")
        
        logger.info(f"   证据汇总:")
        for j, evidence in enumerate(rel.evidence_list[:2], 1):  # 只显示前2条
            logger.info(f"     [{j}] {evidence[:80]}...")
    
    # 对比单源 vs 多源知识
    logger.info("\n\n📈 单源 vs 多源知识对比:")
    single_source_entities = [e for e in kg.entities.values() if e.source_count == 1]
    multi_source_entities = [e for e in kg.entities.values() if e.source_count > 1]
    
    if single_source_entities and multi_source_entities:
        avg_conf_single = sum(e.confidence for e in single_source_entities) / len(single_source_entities)
        avg_conf_multi = sum(e.confidence for e in multi_source_entities) / len(multi_source_entities)
        
        logger.info(f"  单源实体平均置信度: {avg_conf_single:.3f}")
        logger.info(f"  多源实体平均置信度: {avg_conf_multi:.3f}")
        logger.info(f"  置信度提升: {(avg_conf_multi - avg_conf_single):.3f} ({(avg_conf_multi/avg_conf_single - 1)*100:.1f}%)")
    
    return kg


def example_query_context_integration():
    """
    示例：Query上下文融入
    
    演示如何利用query相关度过滤和排序知识
    """
    logger.info("\n\n" + "="*80)
    logger.info("示例: Query上下文融入")
    logger.info("="*80 + "\n")
    
    # 初始化框架
    framework = DynaAgentKG_Causal(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4"
    )
    
    # 明确的用户query
    query = "二甲双胍如何预防心血管疾病"
    
    # 综述文档（包含相关和不太相关的内容）
    review_documents = [
        {
            "id": "PMID_11111111",
            "text": """
            Metformin is the first-line medication for type 2 diabetes. Beyond glucose control,
            metformin has important cardiovascular benefits. It prevents cardiovascular events
            through multiple mechanisms:

            1. Metformin activates AMPK (AMP-activated protein kinase), which improves
               endothelial function and prevents atherosclerosis.

            2. It reduces inflammation by inhibiting NF-κB signaling, which prevents
               vascular inflammation and plaque formation.

            3. Metformin improves lipid profiles by reducing LDL cholesterol and triglycerides.

            4. It has direct anti-thrombotic effects by reducing platelet aggregation.

            Clinical trials show that metformin prevents myocardial infarction and stroke
            in diabetic patients. The UKPDS study demonstrated a 39% reduction in MI risk.

            Side note: Insulin therapy also treats diabetes but may increase weight gain.
            """
        }
    ]
    
    logger.info(f"用户Query: {query}\n")
    logger.info("运行框架并评估query相关度...\n")
    
    # 运行框架
    kg = framework.run(query, review_documents, max_agents=4)
    
    # 保存的原始query
    logger.info(f"✅ 保存的原始Query: {kg.metadata.get('original_query')}\n")
    
    # 按query相关度排序
    logger.info("📊 按Query相关度排序的知识:\n")
    
    # 实体相关度
    entities_with_relevance = [
        e for e in kg.entities.values() 
        if e.query_relevance is not None
    ]
    entities_sorted = sorted(
        entities_with_relevance, 
        key=lambda x: x.query_relevance, 
        reverse=True
    )
    
    logger.info("高相关度实体 (Top 5):")
    for i, entity in enumerate(entities_sorted[:5], 1):
        logger.info(f"  {i}. {entity.name}")
        logger.info(f"     相关度: {entity.query_relevance:.2f}")
        logger.info(f"     类型: {entity.entity_type}")
        logger.info(f"     置信度: {entity.confidence:.3f}\n")
    
    # 关系相关度
    relations_with_relevance = [
        r for r in kg.relations
        if r.query_relevance is not None
    ]
    relations_sorted = sorted(
        relations_with_relevance,
        key=lambda x: x.query_relevance,
        reverse=True
    )
    
    logger.info("\n高相关度关系 (Top 5):")
    for i, rel in enumerate(relations_sorted[:5], 1):
        head_name = kg.entities[rel.head_entity].name if rel.head_entity in kg.entities else "Unknown"
        tail_name = kg.entities[rel.tail_entity].name if rel.tail_entity in kg.entities else "Unknown"
        
        logger.info(f"  {i}. {head_name} --[{rel.relation_type}]--> {tail_name}")
        logger.info(f"     相关度: {rel.query_relevance:.2f}")
        logger.info(f"     置信度: {rel.confidence:.3f}")
        logger.info(f"     证据: {rel.evidence[:80] if rel.evidence else 'N/A'}...\n")
    
    # 过滤高相关度知识
    high_relevance_threshold = 0.7
    high_rel_entities = [e for e in entities_with_relevance if e.query_relevance >= high_relevance_threshold]
    high_rel_relations = [r for r in relations_with_relevance if r.query_relevance >= high_relevance_threshold]
    
    logger.info(f"\n💡 高相关度知识统计 (阈值 >= {high_relevance_threshold}):")
    logger.info(f"  - 高相关实体: {len(high_rel_entities)} / {len(kg.entities)}")
    logger.info(f"  - 高相关关系: {len(high_rel_relations)} / {len(kg.relations)}")
    
    return kg


def example_combined_features():
    """
    示例：综合运用两个功能
    
    展示跨综述验证 + Query相关度的组合效果
    """
    logger.info("\n\n" + "="*80)
    logger.info("示例: 综合运用跨综述验证和Query相关度")
    logger.info("="*80 + "\n")
    
    framework = DynaAgentKG_Causal(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4"
    )
    
    query = "糖尿病药物的心血管保护作用"
    
    # 3篇综述
    review_documents = [
        {
            "id": "CardioReview_2023",
            "text": """
            SGLT2 inhibitors have emerged as important cardioprotective agents in diabetes.
            They prevent heart failure by promoting glucose excretion and reducing cardiac preload.
            Empagliflozin prevents cardiovascular death in diabetic patients with heart disease.
            
            GLP-1 receptor agonists also provide cardiovascular benefits. Liraglutide prevents
            major adverse cardiovascular events (MACE) by improving endothelial function and
            reducing inflammation.
            """
        },
        {
            "id": "DiabetesReview_2024",
            "text": """
            Modern diabetes medications offer cardiovascular protection beyond glucose control.
            
            SGLT2 inhibitors prevent hospitalization for heart failure. The mechanism involves
            natriuresis and reduced volume overload. Empagliflozin and dapagliflozin both
            demonstrate significant cardiovascular benefits.
            
            Metformin remains the first-line agent and prevents cardiovascular events through
            AMPK activation and anti-inflammatory effects.
            """
        },
        {
            "id": "PharmReview_2024",
            "text": """
            Cardiovascular outcomes trials have revolutionized diabetes treatment.
            
            GLP-1 agonists like liraglutide and semaglutide prevent cardiovascular death and
            myocardial infarction. They improve endothelial function and reduce atherosclerotic
            plaque formation.
            
            SGLT2 inhibitors have consistent benefits across multiple trials. They prevent
            heart failure regardless of ejection fraction. The cardioprotective mechanisms
            include improved cardiac energetics and reduced oxidative stress.
            """
        }
    ]
    
    logger.info(f"Query: {query}")
    logger.info(f"处理 {len(review_documents)} 篇综述...\n")
    
    kg = framework.run(query, review_documents, max_agents=5)
    
    # 找出同时满足高置信度和高相关度的知识
    logger.info("\n🌟 高质量知识 (跨综述验证 + 高Query相关度):\n")
    
    # 筛选条件
    min_source_count = 2
    min_query_relevance = 0.7
    min_confidence = 0.8
    
    high_quality_entities = [
        e for e in kg.entities.values()
        if e.source_count >= min_source_count
        and e.query_relevance and e.query_relevance >= min_query_relevance
        and e.confidence >= min_confidence
    ]
    
    high_quality_relations = [
        r for r in kg.relations
        if r.source_count >= min_source_count
        and r.query_relevance and r.query_relevance >= min_query_relevance
        and r.confidence >= min_confidence
    ]
    
    logger.info(f"筛选条件:")
    logger.info(f"  - 至少被 {min_source_count} 篇综述验证")
    logger.info(f"  - Query相关度 >= {min_query_relevance}")
    logger.info(f"  - 置信度 >= {min_confidence}\n")
    
    logger.info(f"✅ 高质量实体: {len(high_quality_entities)}")
    for entity in high_quality_entities[:3]:
        logger.info(f"  • {entity.name}")
        logger.info(f"    验证次数: {entity.source_count}, 相关度: {entity.query_relevance:.2f}, 置信度: {entity.confidence:.3f}\n")
    
    logger.info(f"✅ 高质量关系: {len(high_quality_relations)}")
    for rel in high_quality_relations[:3]:
        head_name = kg.entities[rel.head_entity].name if rel.head_entity in kg.entities else "Unknown"
        tail_name = kg.entities[rel.tail_entity].name if rel.tail_entity in kg.entities else "Unknown"
        
        logger.info(f"  • {head_name} --[{rel.relation_type}]--> {tail_name}")
        logger.info(f"    验证次数: {rel.source_count}, 相关度: {rel.query_relevance:.2f}, 置信度: {rel.confidence:.3f}\n")
    
    # 创建高质量知识子图
    logger.info("\n💎 可以基于这些高质量知识构建精炼的知识图谱")
    logger.info(f"   适用于: 临床决策支持、假设生成、文献综述等")
    
    return kg, high_quality_entities, high_quality_relations


def main():
    """主函数"""
    load_dotenv()
    
    if not os.getenv("OPENAI_API_KEY"):
        logger.error("请在.env文件中设置OPENAI_API_KEY")
        return
    
    logger.info("DynaAgentKG - 新功能演示")
    logger.info("="*80)
    
    try:
        # 示例1: 跨综述一致性加权
        kg1 = example_cross_review_weighting()
        
        # 示例2: Query上下文融入
        kg2 = example_query_context_integration()
        
        # 示例3: 综合运用
        kg3, high_q_entities, high_q_relations = example_combined_features()
        
        logger.info("\n\n" + "="*80)
        logger.info("✅ 所有示例运行完成!")
        logger.info("="*80)
        
    except Exception as e:
        logger.error(f"运行出错: {e}", exc_info=True)


if __name__ == "__main__":
    main()
