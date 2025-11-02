# Benchmark 数据集准备指南

## 📋 数据集格式说明

### 基本结构

```python
benchmark_dataset = {
    "name": "数据集名称",
    "query": "用户查询",
    "documents": [
        {
            "id": "文档ID",
            "text": "文档内容"
        }
    ],
    "gold_kg": KnowledgeGraph对象  # 可选,用于评估
}
```

## 📊 示例数据集

### 数据集1: 糖尿病-心血管疾病(因果推断)

```python
dataset_diabetes_cvd = {
    "name": "Diabetes-CVD-Causal",
    "query": "糖尿病与心血管疾病的因果关联机制",
    "documents": [
        {
            "id": "PMID_12345678",
            "text": """
            Type 2 diabetes mellitus (T2DM) is a well-established causal risk factor 
            for cardiovascular disease (CVD). The causal pathway involves multiple 
            mechanisms:

            1. Hyperglycemia causes endothelial dysfunction through increased oxidative 
               stress. This directly leads to atherosclerosis.

            2. Advanced glycation end products (AGEs) accumulate in diabetic patients. 
               AGEs cause vascular inflammation, which promotes atherosclerotic plaque 
               formation.

            3. Insulin resistance causes dyslipidemia. Elevated triglycerides and low 
               HDL cholesterol directly contribute to ASCVD.

            4. Chronic inflammation in diabetes, marked by elevated C-reactive protein 
               (CRP), regulates vascular smooth muscle cell proliferation.

            5. Metformin treats diabetes by improving insulin sensitivity. It may also 
               prevent cardiovascular events through anti-inflammatory effects.

            6. SGLT2 inhibitors prevent heart failure by promoting natriuresis and 
               reducing cardiac preload.
            """
        },
        {
            "id": "PMID_23456789",
            "text": """
            Molecular mechanisms linking diabetes to cardiovascular complications:

            Chronic hyperglycemia causes mitochondrial dysfunction in endothelial cells,
            leading to increased reactive oxygen species (ROS) production. ROS damages
            vascular endothelium and promotes inflammatory responses.

            The RAAS system is hyperactivated in diabetes. Angiotensin II causes 
            vasoconstriction and promotes cardiac hypertrophy. ACE inhibitors and ARBs
            prevent these effects and reduce cardiovascular mortality.

            NLRP3 inflammasome activation in diabetes causes chronic inflammation. This
            pathway regulates IL-1β secretion, which promotes atherosclerosis.
            """
        }
    ],
    "gold_kg": None  # 在实际使用时应提供标注的知识图谱
}
```

### 数据集2: 阿尔茨海默病(时间序列)

```python
dataset_alzheimers = {
    "name": "Alzheimers-Temporal-Progression",
    "query": "阿尔茨海默病的疾病进展阶段和时间线",
    "documents": [
        {
            "id": "PMID_34567890",
            "text": """
            Alzheimer's disease (AD) progression follows a characteristic temporal 
            sequence:

            Phase 1 (15-20 years before diagnosis): Preclinical phase begins with 
            amyloid-beta accumulation in the brain. This occurs before any cognitive 
            symptoms.

            Phase 2 (10-15 years before diagnosis): Tau protein pathology develops 
            after amyloid deposition. Neurofibrillary tangles form.

            Phase 3 (5-10 years before diagnosis): Neurodegeneration begins. 
            Hippocampal atrophy becomes detectable on MRI.

            Phase 4 (3-5 years before diagnosis): Mild Cognitive Impairment (MCI) 
            emerges. Memory problems occur but independence is maintained.

            Phase 5 (0-2 years): MCI progresses to mild AD. Significant memory 
            impairment and confusion appear.

            Phase 6 (2-6 years after diagnosis): Moderate AD. Increased confusion, 
            language difficulties, and behavioral changes emerge.

            Phase 7 (6+ years): Severe AD. Complete loss of communication ability 
            and total dependence.
            """
        },
        {
            "id": "PMID_45678901",
            "text": """
            Biomarker temporal sequence in Alzheimer's disease:

            First change (15-20 years before symptoms): Decreased CSF amyloid-beta 42 
            levels.

            Second change (10-15 years before symptoms): Brain amyloid PET imaging 
            becomes positive. This follows CSF changes.

            Third change (5-10 years before symptoms): Tau PET shows abnormalities 
            in temporal lobes. This occurs after amyloid positivity.

            Fourth change (5-7 years before diagnosis): Hippocampal atrophy on MRI. 
            Atrophy accelerates as disease progresses.

            Fifth change (3-5 years before diagnosis): Episodic memory decline begins. 
            This is the first cognitive domain affected.

            Sixth change (1-2 years before diagnosis): Executive function and language 
            abilities decline later.

            Throughout progression: Microglial activation increases during MCI stage. 
            IL-6 and TNF-alpha rise in parallel with cognitive decline.
            """
        }
    ],
    "gold_kg": None
}
```

### 数据集3: 癌症免疫治疗(因果推断)

```python
dataset_cancer_immunotherapy = {
    "name": "Cancer-Immunotherapy-Mechanisms",
    "query": "PD-1/PD-L1抑制剂治疗癌症的作用机制",
    "documents": [
        {
            "id": "PMID_56789012",
            "text": """
            PD-1/PD-L1 checkpoint inhibitors work through multiple causal mechanisms:

            1. Cancer cells express PD-L1. This causes T cell exhaustion by binding to 
               PD-1 on T cells.

            2. PD-1/PD-L1 inhibitors block this interaction. Blocking prevents T cell 
               exhaustion and reactivates anti-tumor immunity.

            3. Pembrolizumab (anti-PD-1) treats melanoma by restoring T cell function. 
               This causes tumor regression in 40-50% of patients.

            4. TMB (tumor mutational burden) regulates response to checkpoint inhibitors. 
               High TMB causes increased neoantigen presentation, which enhances 
               immunotherapy effectiveness.

            5. Gut microbiome composition affects immunotherapy response. Bacteroides 
               fragilis promotes immune activation, while dysbiosis causes treatment 
               resistance.
            """
        }
    ],
    "gold_kg": None
}
```

## 🏗️ 创建金标准图谱

### 方法1: 手工标注

```python
from models import KnowledgeGraph, Entity, Relation, EntityType, RelationType

# 创建金标准图谱
gold_kg = KnowledgeGraph()

# 添加实体
e1 = Entity(
    name="Type 2 Diabetes",
    entity_type=EntityType.DISEASE,
    umls_code="C0011860",
    definition="A metabolic disorder characterized by insulin resistance"
)

e2 = Entity(
    name="Cardiovascular Disease",
    entity_type=EntityType.DISEASE,
    umls_code="C0007222",
    definition="Disease affecting the heart and blood vessels"
)

e3 = Entity(
    name="Hyperglycemia",
    entity_type=EntityType.SYMPTOM,
    definition="Elevated blood glucose levels"
)

gold_kg.add_entity(e1)
gold_kg.add_entity(e2)
gold_kg.add_entity(e3)

# 添加关系
r1 = Relation(
    head_entity=e1.id,
    relation_type=RelationType.CAUSES,
    tail_entity=e3.id,
    confidence=1.0,
    evidence="Diabetes is characterized by chronic hyperglycemia"
)

r2 = Relation(
    head_entity=e3.id,
    relation_type=RelationType.CAUSES,
    tail_entity=e2.id,
    confidence=0.95,
    evidence="Hyperglycemia leads to endothelial dysfunction and atherosclerosis"
)

gold_kg.add_relation(r1)
gold_kg.add_relation(r2)
```

### 方法2: 从现有数据库导入

```python
def import_from_umls(concept_ids):
    """从UMLS导入金标准"""
    gold_kg = KnowledgeGraph()
    
    for concept_id in concept_ids:
        # 查询UMLS获取实体信息
        entity_info = query_umls(concept_id)
        
        entity = Entity(
            name=entity_info['preferred_term'],
            entity_type=map_semantic_type(entity_info['semantic_type']),
            umls_code=concept_id,
            definition=entity_info['definition']
        )
        
        gold_kg.add_entity(entity)
    
    # 导入关系
    for rel in query_umls_relations(concept_ids):
        relation = Relation(
            head_entity=rel['source_id'],
            relation_type=map_relation_type(rel['type']),
            tail_entity=rel['target_id'],
            confidence=1.0,
            evidence="UMLS database"
        )
        gold_kg.add_relation(relation)
    
    return gold_kg
```

## 📊 完整Benchmark示例

```python
# benchmark_datasets.py

from models import KnowledgeGraph, Entity, Relation, EntityType, RelationType

def create_benchmark_datasets():
    """创建完整的benchmark数据集"""
    
    datasets = []
    
    # 数据集1: 简单因果关系
    datasets.append({
        "name": "Simple-Causal",
        "complexity": "simple",
        "query": "阿司匹林如何预防心脏病",
        "documents": [...],  # 2-3个文档
        "gold_kg": create_gold_kg_simple_causal(),
        "expected_agents": 3,
        "expected_time": "3-5 minutes"
    })
    
    # 数据集2: 中等复杂度多跳推理
    datasets.append({
        "name": "Medium-MultiHop",
        "complexity": "medium",
        "query": "糖尿病通过哪些中介因素导致心血管疾病",
        "documents": [...],  # 4-6个文档
        "gold_kg": create_gold_kg_medium(),
        "expected_agents": 5,
        "expected_time": "10-15 minutes"
    })
    
    # 数据集3: 复杂时序分析
    datasets.append({
        "name": "Complex-Temporal",
        "complexity": "complex",
        "query": "从健康到阿尔茨海默病的完整演化过程",
        "documents": [...],  # 8-10个文档
        "gold_kg": create_gold_kg_complex_temporal(),
        "expected_agents": 7,
        "expected_time": "20-30 minutes"
    })
    
    return datasets

def create_gold_kg_simple_causal():
    """创建简单因果关系的金标准"""
    kg = KnowledgeGraph()
    
    # 实体
    aspirin = Entity(
        name="Aspirin",
        entity_type=EntityType.DRUG,
        definition="Antiplatelet medication"
    )
    
    platelet_aggregation = Entity(
        name="Platelet Aggregation",
        entity_type=EntityType.MECHANISM,
        definition="Process of platelet clumping"
    )
    
    heart_disease = Entity(
        name="Heart Disease",
        entity_type=EntityType.DISEASE,
        definition="Cardiovascular disorders"
    )
    
    kg.add_entity(aspirin)
    kg.add_entity(platelet_aggregation)
    kg.add_entity(heart_disease)
    
    # 关系
    r1 = Relation(
        head_entity=aspirin.id,
        relation_type=RelationType.PREVENTS,
        tail_entity=platelet_aggregation.id,
        confidence=1.0
    )
    
    r2 = Relation(
        head_entity=platelet_aggregation.id,
        relation_type=RelationType.CAUSES,
        tail_entity=heart_disease.id,
        confidence=0.9
    )
    
    kg.add_relation(r1)
    kg.add_relation(r2)
    
    return kg
```

## 📝 数据集准备清单

### 1. 文档准备

- [ ] 收集高质量综述文献
- [ ] 确保文档涵盖query的各个方面
- [ ] 文档长度适中(500-2000词)
- [ ] 包含明确的实体和关系描述
- [ ] 提供PMID或其他标识符

### 2. Query设计

- [ ] Query清晰具体
- [ ] 包含明确的实体
- [ ] 指定关系类型(因果/时序/等)
- [ ] 复杂度分级(simple/medium/complex)

### 3. 金标准准备(可选但推荐)

- [ ] 标注核心实体(至少10-20个)
- [ ] 标注关键关系(至少15-30个)
- [ ] 包含置信度评分
- [ ] 提供证据句子
- [ ] 使用标准医学本体(UMLS等)

### 4. 元数据

- [ ] 数据集名称
- [ ] 创建日期
- [ ] 标注人员
- [ ] 预期难度
- [ ] 领域标签

## 🔍 质量检查

### 文档质量

```python
def validate_document(doc):
    """验证文档质量"""
    checks = {
        "has_id": bool(doc.get("id")),
        "has_text": bool(doc.get("text")),
        "text_length": len(doc.get("text", "")) > 100,
        "contains_entities": check_entity_presence(doc["text"]),
        "contains_relations": check_relation_patterns(doc["text"])
    }
    return all(checks.values()), checks
```

### 金标准一致性

```python
def validate_gold_kg(kg):
    """验证金标准图谱"""
    issues = []
    
    # 检查孤立节点
    connected_entities = set()
    for rel in kg.relations:
        connected_entities.add(rel.head_entity)
        connected_entities.add(rel.tail_entity)
    
    isolated = set(kg.entities.keys()) - connected_entities
    if isolated:
        issues.append(f"Isolated entities: {isolated}")
    
    # 检查置信度
    for rel in kg.relations:
        if not 0 <= rel.confidence <= 1:
            issues.append(f"Invalid confidence: {rel.confidence}")
    
    # 检查证据
    for rel in kg.relations:
        if not rel.evidence:
            issues.append(f"Missing evidence for relation: {rel.id}")
    
    return len(issues) == 0, issues
```

## 💡 最佳实践

1. **多样性**: 包含不同复杂度、不同领域的数据集
2. **平衡性**: 简单:中等:复杂 = 3:4:3
3. **真实性**: 使用真实的医学文献
4. **标注质量**: 多人标注并一致性检查
5. **持续更新**: 根据评估结果改进数据集

使用这些示例和指南,你可以创建高质量的benchmark数据集来评估DynaAgentKG框架!
