"""
禾赛需求智能匹配系统 Demo
技术栈：Gradio + Milvus + 智谱AI (embedding-3 + glm-4-flash)

整体流程：
1. 启动时：加载模拟的标准需求数据 → 逐条调用智谱AI将文本转为2048维向量 → 存入Milvus向量数据库
2. 用户输入新需求 → 同样转为向量 → 在Milvus中检索最相似的标准需求（余弦相似度）
3. 将检索结果送给LLM（glm-4-flash）生成匹配分析报告
4. 展示：匹配到的标准需求条目 + AI分析 + 历史记录

依赖服务：
- Milvus向量数据库（Docker，端口19530）
- 智谱AI API（外网，embedding-3 + glm-4-flash）
"""
import os
import json
import time
import logging
from datetime import datetime

# ==================== 日志配置 ====================
# 设置为DEBUG级别，输出所有详细信息，方便排查问题
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("hesai-demo")

log.info("=" * 60)
log.info("禾赛需求智能匹配系统 Demo 启动中...")
log.info("=" * 60)

# ==================== 加载第三方依赖 ====================
# 逐个加载并打印版本，方便定位缺少哪个包

log.info("[1/5] 加载依赖: gradio（Web UI框架）")
import gradio as gr
log.info("[1/5] gradio 加载成功, 版本: %s", gr.__version__)

log.info("[2/5] 加载依赖: pymilvus（Milvus向量数据库客户端）")
from pymilvus import MilvusClient, DataType
log.info("[2/5] pymilvus 加载成功")

log.info("[3/5] 加载依赖: zhipuai（智谱AI SDK，用于文本向量化和LLM对话）")
from zhipuai import ZhipuAI
log.info("[3/5] zhipuai 加载成功")

log.info("[4/5] 加载模拟数据: mock_data（标准需求库的模拟数据）")
from mock_data import STANDARD_REQUIREMENTS, SAMPLE_NEW_REQUIREMENT
log.info("[4/5] 模拟数据加载成功, 共 %d 条标准需求", len(STANDARD_REQUIREMENTS))

# ==================== 全局配置 ====================
# 智谱AI的API密钥，优先从环境变量读取，否则使用默认值
API_KEY = os.environ.get("ZHIPU_API_KEY", "9f052b1650e0461eb4e8579b611048e9.xKevssEHJziAJq0U")
# embedding-3: 智谱的文本嵌入模型，将文本转为2048维浮点向量
EMBEDDING_MODEL = "embedding-3"
# glm-4-flash: 智谱的轻量级对话模型，用于生成匹配分析报告（速度快、成本低）
CHAT_MODEL = "glm-4-flash"
# Milvus向量数据库的连接地址（Docker容器内运行，映射到宿主机19530端口）
MILVUS_URI = os.environ.get("MILVUS_URI", "http://localhost:19530")
# Milvus中存储标准需求的Collection名称（类似关系数据库的"表"）
COLLECTION_NAME = "standard_requirements"
# 智谱embedding-3模型输出的向量维度，固定2048
VECTOR_DIM = 2048

log.info("[5/5] 初始化连接...")
log.info("  智谱AI API Key: %s...%s", API_KEY[:8], API_KEY[-4:])
log.info("  Embedding模型: %s (输出%d维)", EMBEDDING_MODEL, VECTOR_DIM)
log.info("  Chat模型: %s", CHAT_MODEL)
log.info("  Milvus地址: %s", MILVUS_URI)
log.info("  Collection: %s", COLLECTION_NAME)

# ==================== 初始化客户端连接 ====================
# 创建智谱AI客户端（用于调用embedding和chat接口）
client_zhipu = ZhipuAI(api_key=API_KEY)
log.info("  智谱AI客户端初始化成功")

# 创建Milvus客户端（连接到Docker中的Milvus Server）
log.info("  连接Milvus: %s ...", MILVUS_URI)
milvus_client = MilvusClient(uri=MILVUS_URI)
log.info("  Milvus连接成功")

# ==================== 全局状态 ====================
# 入库过程日志列表，记录每条需求的向量化详情，用于在UI的"知识库管理"Tab展示
ingest_log = []
# 匹配历史记录列表，记录每次匹配的时间、触发方式、结果等，展示在UI底部
match_history = []


# ==================== 核心函数 ====================

def get_embedding(text: str) -> list[float]:
    """
    调用智谱AI的embedding-3模型，将文本转为2048维浮点向量。

    参数:
        text: 要向量化的文本（通常是"标题+描述"拼接）
    返回:
        2048维的浮点数列表，表示文本的语义向量

    原理: 语义相近的文本，向量之间的余弦距离更小（相似度更高）。
    这就是后续能用向量检索找到相似需求的基础。
    """
    text_preview = text[:60].replace('\n', ' ')
    log.debug("  调用Embedding API: \"%s...\" (%d字符)", text_preview, len(text))
    t0 = time.time()
    # 调用智谱AI的embedding接口
    resp = client_zhipu.embeddings.create(model=EMBEDDING_MODEL, input=text)
    elapsed = round(time.time() - t0, 2)
    vec = resp.data[0].embedding
    log.debug("  Embedding返回: %d维, 耗时%.2fs, 前3维=[%.4f, %.4f, %.4f]",
              len(vec), elapsed, vec[0], vec[1], vec[2])
    return vec


def create_collection():
    """
    在Milvus中创建Collection（类似关系数据库中的"建表"）。

    Schema设计:
    - id: 工作项ID（主键，VARCHAR），对应飞书工作项的唯一标识
    - vector: 文本嵌入向量（FLOAT_VECTOR, 2048维），用于相似度检索
    - title: 需求标题（VARCHAR）
    - description: 需求描述（VARCHAR）
    - structured_fields: 结构化字段（VARCHAR），如"协议层=TCP；模块=超时重传"
    - source_text: 向量化的原始文本（VARCHAR），即title+description的拼接

    索引: FLAT + COSINE（暴力搜索+余弦相似度，数据量小时最精确）
    """
    log.info("检查Collection是否存在: %s", COLLECTION_NAME)
    if milvus_client.has_collection(COLLECTION_NAME):
        # 每次启动都删除重建，确保数据一致性（Demo用途，生产环境不应这样做）
        log.info("  Collection已存在，删除重建...")
        milvus_client.drop_collection(COLLECTION_NAME)

    # 定义Schema（字段结构）
    schema = milvus_client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=VECTOR_DIM)
    schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name="description", datatype=DataType.VARCHAR, max_length=4096)
    schema.add_field(field_name="structured_fields", datatype=DataType.VARCHAR, max_length=1024)
    schema.add_field(field_name="source_text", datatype=DataType.VARCHAR, max_length=4096)

    # 定义向量索引（FLAT=暴力搜索，COSINE=余弦相似度）
    index_params = milvus_client.prepare_index_params()
    index_params.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")

    # 创建Collection
    milvus_client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=schema,
        index_params=index_params,
    )
    log.info("  Collection创建成功: %s (向量维度=%d, 索引=FLAT/COSINE)", COLLECTION_NAME, VECTOR_DIM)


def init_knowledge_base():
    """
    初始化标准需求知识库：将mock_data中的所有标准需求向量化并存入Milvus。

    流程（逐条处理）:
    1. 拼接向量化文本 = 标题 + 描述（附件类数据不参与向量化，只按ID关联）
    2. 调用智谱AI embedding-3 将文本转为2048维向量
    3. 记录入库过程日志（文本长度、向量维度、耗时、向量预览等）
    4. 将数据（ID、向量、标题、描述、结构化字段、原始文本）加入待插入列表
    5. 全部处理完后，批量插入Milvus

    注意: 每条需求都要调一次智谱API，20条大约需要30-60秒。
    """
    global ingest_log
    ingest_log = []

    log.info("=" * 50)
    log.info("开始初始化标准需求知识库")
    log.info("  Milvus地址: %s", MILVUS_URI)
    log.info("  Collection: %s", COLLECTION_NAME)
    log.info("  向量维度: %d", VECTOR_DIM)
    log.info("  待入库数据: %d 条", len(STANDARD_REQUIREMENTS))
    log.info("=" * 50)

    # 第一步：创建/重建Collection
    create_collection()

    # 第二步：逐条向量化
    data_to_insert = []
    for i, req in enumerate(STANDARD_REQUIREMENTS):
        # 拼接向量化文本（标题+描述，附件不入向量库）
        source_text = f"{req['title']}\n{req['description']}"

        # 调用智谱AI embedding，记录耗时
        t0 = time.time()
        emb = get_embedding(source_text)
        embed_time = round(time.time() - t0, 2)

        # 记录入库过程日志（用于UI展示给客户看）
        log_entry = {
            "step": i + 1,                                         # 第几条
            "id": req["id"],                                       # 工作项ID
            "title": req["title"],                                 # 需求标题
            "source_text_len": len(source_text),                   # 原始文本字符数
            "vector_dim": len(emb),                                # 向量维度（应该是2048）
            "vector_preview": [round(v, 6) for v in emb[:8]],     # 向量前8维预览
            "embed_time_sec": embed_time,                          # embedding耗时（秒）
            "timestamp": datetime.now().strftime("%H:%M:%S"),      # 入库时间
        }
        ingest_log.append(log_entry)

        log.info("[%d/%d] %s - %s", i+1, len(STANDARD_REQUIREMENTS), req['id'], req['title'])
        log.info("  文本: %d字符 → 向量: %d维 (%.2fs)", len(source_text), len(emb), embed_time)
        log.debug("  向量预览: [%s, ...]", ', '.join(f'{v:.4f}' for v in emb[:5]))

        # 准备插入数据（description和source_text截断到4000字符，防止超出Milvus字段长度限制）
        data_to_insert.append({
            "id": req["id"],
            "vector": emb,
            "title": req["title"],
            "description": req["description"][:4000],
            "structured_fields": req.get("structured_fields", ""),
            "source_text": source_text[:4000],
        })

    # 第三步：批量插入Milvus（比逐条插入快很多）
    log.info("批量写入Milvus: %d 条...", len(data_to_insert))
    t_insert = time.time()
    milvus_client.insert(collection_name=COLLECTION_NAME, data=data_to_insert)
    log.info("批量写入完成, 耗时%.2fs", time.time() - t_insert)
    log.info("=" * 50)
    log.info("知识库初始化完成! 共 %d 条标准需求已存入 Milvus", len(data_to_insert))
    log.info("Milvus地址: %s", MILVUS_URI)
    log.info("=" * 50)


def search_similar(query_text: str, top_k: int = 5) -> list[dict]:
    """
    在Milvus中检索与输入文本最相似的标准需求。

    流程:
    1. 将查询文本通过embedding-3转为2048维向量
    2. 在Milvus中按余弦相似度（COSINE）检索最相似的top_k条记录
    3. 返回匹配结果列表，每条包含：id、title、description、structured_fields、similarity

    参数:
        query_text: 新需求的文本内容
        top_k: 返回最相似的前N条（默认5）
    返回:
        匹配结果列表，按相似度从高到低排序
    """
    log.info("向量检索: top_k=%d, 输入文本%d字符", top_k, len(query_text))
    # 第一步：将查询文本转为向量
    query_emb = get_embedding(query_text)
    # 第二步：在Milvus中检索
    log.info("开始Milvus向量检索...")
    t_search = time.time()
    results = milvus_client.search(
        collection_name=COLLECTION_NAME,
        data=[query_emb],                                              # 查询向量
        limit=top_k,                                                   # 返回前N条
        output_fields=["id", "title", "description", "structured_fields"],  # 需要返回的字段
        search_params={"metric_type": "COSINE"},                       # 使用余弦相似度
    )

    log.info("Milvus检索完成, 耗时%.2fs, 返回%d条", time.time() - t_search, len(results[0]))

    # 第三步：整理结果
    matches = []
    for hit in results[0]:
        m = {
            "id": hit["entity"]["id"],                                 # 工作项ID
            "title": hit["entity"]["title"],                           # 需求标题
            "description": hit["entity"]["description"],               # 需求描述
            "structured_fields": hit["entity"].get("structured_fields", ""),  # 结构化字段
            "similarity": round(hit["distance"], 4),                   # 余弦相似度（0~1，越大越相似）
        }
        matches.append(m)
        log.info("  匹配: [%s] %s (相似度=%.4f)", m["id"], m["title"], m["similarity"])
    return matches


def generate_match_analysis(new_req: str, matches: list[dict]) -> str:
    """
    调用LLM（glm-4-flash）生成匹配分析报告。

    将新需求和匹配到的标准需求一起发给LLM，让它分析：
    1. 整体可复用比例
    2. 每条匹配的关系（完全匹配/部分匹配/不匹配）
    3. 具体差异点和修改建议

    参数:
        new_req: 新需求文本
        matches: 向量检索返回的匹配结果列表
    返回:
        LLM生成的Markdown格式分析报告
    """
    # 拼接通用库匹配内容，作为LLM的输入上下文
    lib_text = ""
    for m in matches:
        lib_text += f"[{m['id']}] {m['title']}（相似度: {m['similarity']:.2f}）\n{m['description']}\n\n"

    # 构造提示词，引导LLM按固定格式输出分析报告
    prompt = f"""你是一个需求匹配分析专家。用户提交了一条新需求，系统从通用需求库中检索到了最相似的标准需求条目。

请分析：
1. 整体可复用比例（百分比）
2. 每条匹配到的标准需求与新需求之间的关系（完全匹配/部分匹配/不匹配）
3. 具体差异点和需要修改的地方

**新需求内容：**
{new_req}

**通用需求库匹配结果：**
{lib_text}

请按以下格式输出：

## AI 语义匹配分析

**判断：** [整体判断，可复用比例]

**匹配明细：**
[逐条分析每个匹配项]

**具体差异项+修改点：**
[列出需要修改的具体内容]"""

    # 调用智谱AI的chat接口，temperature=0.3让输出更稳定
    resp = client_zhipu.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return resp.choices[0].message.content


def do_match(new_requirement: str, top_k: int, threshold: float, trigger_type: str = "手动"):
    """
    执行完整的需求匹配流程，返回格式化的展示内容。
    这是UI按钮点击后调用的主函数。

    流程:
    1. 调用search_similar()进行向量检索，获取top_k条匹配结果
    2. 按相似度阈值将结果分为"高置信"和"低置信"两组
    3. 只将高置信结果送给LLM生成分析报告（低置信的不浪费LLM调用）
    4. 格式化展示内容：高置信结果详细展示，低置信折叠显示
    5. 记录本次匹配到历史记录

    参数:
        new_requirement: 用户输入的新需求文本
        top_k: 返回匹配数量（由UI滑块控制）
        threshold: 相似度阈值（由UI滑块控制，默认0.75）
        trigger_type: 触发方式，"自动"或"手动"（区分两个按钮）
    返回:
        三元组 (匹配结果展示, AI分析报告, 历史记录表格) — 分别对应UI中的三个Markdown区域
    """
    log.info("=" * 50)
    log.info("开始需求匹配 [触发=%s, top_k=%d, 阈值=%.2f]", trigger_type, top_k, threshold)
    log.info("输入文本: %d字符", len(new_requirement.strip()))
    if not new_requirement.strip():
        log.warning("输入为空，跳过")
        return "请输入新需求内容", "", ""

    # 第一步：向量检索，获取所有匹配结果
    all_matches = search_similar(new_requirement, top_k=top_k)

    # 第二步：按阈值分组
    # 高置信：相似度 >= 阈值，认为是有效匹配
    high_matches = [m for m in all_matches if m["similarity"] >= threshold]
    # 低置信：相似度 < 阈值，仅供参考，折叠显示
    low_matches = [m for m in all_matches if m["similarity"] < threshold]
    log.info("阈值过滤: %d条高置信(>=%.2f) + %d条低置信", len(high_matches), threshold, len(low_matches))

    # 第三步：只对高置信结果调用LLM生成分析
    if high_matches:
        log.info("调用LLM生成匹配分析 (%d条高置信结果)...", len(high_matches))
        t_llm = time.time()
        analysis = generate_match_analysis(new_requirement, high_matches)
        log.info("LLM分析完成, 耗时%.2fs, 输出%d字符", time.time() - t_llm, len(analysis))
    else:
        # 没有高置信结果时，直接给出提示，不调用LLM
        analysis = "## AI 语义匹配分析\n\n**判断：** 未找到高置信度的匹配结果（所有结果相似度均低于阈值 {:.0%}）。\n\n建议：\n1. 补充更详细的需求描述再重试\n2. 该需求可能是全新需求，通用库中暂无覆盖".format(threshold)

    # 第四步：构造Markdown格式的展示内容
    lib_display = ""
    # 高置信结果：详细展示每条的ID、标题、相似度、描述、结构化字段
    if high_matches:
        lib_display += f"### 匹配到 {len(high_matches)} 条相似需求（相似度 >= {threshold:.0%}）\n\n"
        for m in high_matches:
            lib_display += f"**[{m['id']}]** {m['title']}\n"
            lib_display += f"- 相似度: **{m['similarity']:.2f}**\n"
            lib_display += f"- 描述: {m['description']}\n"
            if m["structured_fields"]:
                lib_display += f"- 结构化字段: {m['structured_fields']}\n"
            lib_display += "\n---\n\n"
    else:
        lib_display += f"### 未找到高置信匹配（阈值: {threshold:.0%}）\n\n"

    # 低置信结果：折叠显示（HTML details标签），用删除线标记表示不推荐
    if low_matches:
        lib_display += f"<details><summary>低置信结果（仅参考，相似度 < {threshold:.0%}，共{len(low_matches)}条）</summary>\n\n"
        for m in low_matches:
            lib_display += f"~~[{m['id']}] {m['title']}~~ — 相似度: {m['similarity']:.2f}\n\n"
        lib_display += "</details>\n"

    # 第五步：记录匹配历史
    record = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),      # 匹配时间
        "trigger": trigger_type,                                    # 触发方式（自动/手动）
        "match_count": len(high_matches),                           # 高置信匹配数
        "total_searched": len(all_matches),                         # 总检索数
        "threshold": f"{threshold:.0%}",                            # 使用的阈值
        "top_match_id": high_matches[0]["id"] if high_matches else "无匹配",  # 最佳匹配ID
        "top_similarity": f"{high_matches[0]['similarity']:.2f}" if high_matches else "-",  # 最高相似度
    }
    match_history.append(record)

    # 构造历史记录表格（Markdown表格格式）
    history_display = "| 时间 | 触发方式 | 匹配数 | 阈值 | 最佳匹配 | 相似度 |\n"
    history_display += "|------|---------|--------|------|---------|--------|\n"
    for h in reversed(match_history):  # 最新的在最上面
        history_display += f"| {h['time']} | {h['trigger']} | {h['match_count']}/{h['total_searched']} | {h['threshold']} | {h['top_match_id']} | {h['top_similarity']} |\n"

    return lib_display, analysis, history_display


# ==================== UI辅助函数 ====================

def get_ingest_log_display():
    """
    展示向量化入库过程日志。
    在UI的"知识库管理"Tab中，点击"查看入库过程日志"按钮时调用。
    将ingest_log列表格式化为Markdown表格展示。
    """
    if not ingest_log:
        return "知识库尚未初始化"

    md = "## 向量化入库过程日志\n\n"
    md += f"**Milvus 地址**: `{MILVUS_URI}`\n"
    md += f"**Collection**: `{COLLECTION_NAME}`\n"
    md += f"**Embedding 模型**: 智谱AI `{EMBEDDING_MODEL}` ({VECTOR_DIM}维)\n"
    md += f"**总条目数**: {len(ingest_log)}\n\n"
    md += "---\n\n"

    # 逐条展示每条需求的入库详情
    for entry in ingest_log:
        md += f"### [{entry['step']}/{len(ingest_log)}] {entry['id']} — {entry['title']}\n\n"
        md += f"| 属性 | 值 |\n"
        md += f"|------|----|\n"
        md += f"| 原始文本长度 | {entry['source_text_len']} 字符 |\n"
        md += f"| 向量维度 | {entry['vector_dim']} 维 |\n"
        md += f"| Embedding耗时 | {entry['embed_time_sec']} 秒 |\n"
        md += f"| 入库时间 | {entry['timestamp']} |\n"
        md += f"| 向量预览(前8维) | `{entry['vector_preview']}` |\n\n"

    return md


def browse_vector_db():
    """
    浏览Milvus中的向量数据。
    在UI的"向量库浏览"Tab中，点击"刷新数据"按钮时调用。
    查询Milvus中所有数据并格式化为Markdown展示，包含：
    - 连接信息（方便客户了解如何用代码访问）
    - 数据表格（每条记录的ID、标题、描述预览、向量预览）
    - Collection Schema（字段定义）
    """
    try:
        # 查询所有数据（limit=100，Demo数据量小，足够了）
        results = milvus_client.query(
            collection_name=COLLECTION_NAME,
            filter="",                                                     # 空filter=查询全部
            output_fields=["id", "title", "description", "structured_fields", "vector"],
            limit=100,
        )
    except Exception as e:
        return f"查询失败: {e}"

    if not results:
        return "向量库为空"

    md = f"## Milvus 向量库数据浏览\n\n"
    md += f"**Milvus 地址**: `{MILVUS_URI}`\n"
    md += f"**Collection**: `{COLLECTION_NAME}`\n"
    md += f"**总记录数**: {len(results)}\n"
    md += f"**向量维度**: {VECTOR_DIM}\n"
    md += f"**索引类型**: FLAT (COSINE)\n\n"
    md += "---\n\n"

    # 连接信息（方便客户了解如何用代码访问Milvus）
    md += "### 连接信息（生产环境替换地址即可）\n\n"
    md += "```python\n"
    md += "from pymilvus import MilvusClient\n\n"
    md += f"# 当前Demo连接\n"
    md += f'client = MilvusClient(uri="{MILVUS_URI}")\n\n'
    md += "# 生产模式（Milvus Server）\n"
    md += '# client = MilvusClient(uri="http://<服务器IP>:19530")\n'
    md += "# 如需认证:\n"
    md += '# client = MilvusClient(uri="http://<IP>:19530", token="root:Milvus")\n'
    md += "```\n\n"
    md += "---\n\n"

    # 数据表格（每条记录展示：序号、ID、标题、描述前50字、向量前5维）
    md += "### 存储数据一览\n\n"
    md += "| # | ID | 标题 | 描述(前50字) | 向量(前5维) |\n"
    md += "|---|-----|------|-------------|-------------|\n"
    for i, row in enumerate(results):
        desc_preview = row.get("description", "")[:50] + "..."
        vec = row.get("vector", [])
        vec_preview = ", ".join(f"{v:.3f}" for v in vec[:5]) + ", ..." if vec else "-"
        md += f"| {i+1} | {row['id']} | {row['title']} | {desc_preview} | `[{vec_preview}]` |\n"

    # Collection Schema信息
    md += "\n\n### Collection Schema\n\n"
    md += "| 字段名 | 类型 | 说明 |\n"
    md += "|--------|------|------|\n"
    md += "| id | VARCHAR(64) | 工作项ID（主键） |\n"
    md += f"| vector | FLOAT_VECTOR({VECTOR_DIM}) | 文本嵌入向量 |\n"
    md += "| title | VARCHAR(512) | 需求标题 |\n"
    md += "| description | VARCHAR(4096) | 需求描述 |\n"
    md += "| structured_fields | VARCHAR(1024) | 结构化字段 |\n"
    md += "| source_text | VARCHAR(4096) | 向量化源文本 |\n"

    return md


def add_single_requirement(req_id, title, description, structured_fields):
    """
    手动添加一条需求到知识库（用于演示入库过程）。
    在UI的"知识库管理"Tab中，填写表单后点击"向量化并入库"按钮时调用。

    流程: 拼接文本 → 调用embedding → 插入Milvus → 返回入库详情

    参数:
        req_id: 需求ID（如 R-NEW-001）
        title: 需求标题
        description: 需求描述
        structured_fields: 结构化字段（可选）
    返回:
        入库结果的Markdown展示（ID、文本长度、向量维度、耗时、向量预览）
    """
    if not req_id.strip() or not title.strip() or not description.strip():
        return "请填写ID、标题和描述"

    # 拼接向量化文本
    source_text = f"{title}\n{description}"

    # 调用智谱AI embedding
    t0 = time.time()
    emb = get_embedding(source_text)
    embed_time = round(time.time() - t0, 2)

    # 插入Milvus
    milvus_client.insert(
        collection_name=COLLECTION_NAME,
        data=[{
            "id": req_id.strip(),
            "vector": emb,
            "title": title.strip(),
            "description": description.strip()[:4000],
            "structured_fields": structured_fields.strip() if structured_fields else "",
            "source_text": source_text[:4000],
        }],
    )

    # 记录到入库日志
    log_entry = {
        "step": len(ingest_log) + 1,
        "id": req_id.strip(),
        "title": title.strip(),
        "source_text_len": len(source_text),
        "vector_dim": len(emb),
        "vector_preview": [round(v, 6) for v in emb[:8]],
        "embed_time_sec": embed_time,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }
    ingest_log.append(log_entry)

    # 返回入库详情
    result = f"**入库成功！**\n\n"
    result += f"- ID: `{req_id.strip()}`\n"
    result += f"- 标题: {title.strip()}\n"
    result += f"- 文本长度: {len(source_text)} 字符\n"
    result += f"- 向量维度: {len(emb)} 维\n"
    result += f"- Embedding耗时: {embed_time} 秒\n"
    result += f"- 向量预览: `[{', '.join(f'{v:.4f}' for v in emb[:8])}, ...]`\n"

    return result


# ==================== 数据搜索功能（新增Tab用） ====================

def do_filter_query(filter_expr: str):
    """
    条件过滤查询（传统数据库能力）。
    直接把用户输入的filter表达式发给Milvus执行。

    参数:
        filter_expr: Milvus过滤表达式，如 title like "%TCP%"
    返回:
        执行的表达式 + 查询结果的Markdown表格
    """
    expr = filter_expr.strip()

    # 智能识别：如果用户直接输入了一个值而不是完整的表达式，自动补全
    if expr and not any(op in expr for op in ["==", "!=", "like", "in", "not in", ">", "<", ">=", "<="]):
        # 看起来像ID（R-开头）
        if expr.startswith("R-"):
            expr = f'id == "{expr}"'
        else:
            # 当作关键词，在title中模糊搜索
            expr = f'title like "%{expr}%"'
        log.info("智能补全: 用户输入 '%s' → 自动转为 '%s'", filter_expr.strip(), expr)

    log.info("条件过滤查询: filter=%s", expr)
    try:
        t0 = time.time()
        results = milvus_client.query(
            collection_name=COLLECTION_NAME,
            filter=expr if expr else "",
            output_fields=["id", "title", "description", "structured_fields"],
            limit=50,
        )
        elapsed = round(time.time() - t0, 3)
    except Exception as e:
        return f"**查询失败**: `{e}`\n\n**提示**: 请检查表达式格式，正确示例：`title like \"%TCP%\"`、`id == \"R-TCP-001\"`"

    original_note = ""
    if expr != filter_expr.strip():
        original_note = f"**用户输入**: `{filter_expr.strip()}` → **自动转为**: `{expr}`\n\n"

    md = original_note
    md += f"**执行的Filter表达式**: `{expr or '(空=查询全部)'}`\n\n"
    md += f"**返回结果**: {len(results)} 条 (耗时 {elapsed}s)\n\n"

    if not results:
        md += "> 没有匹配的数据\n"
        return md

    md += "| # | ID | 标题 | 描述(前60字) | 结构化字段 |\n"
    md += "|---|-----|------|-------------|------------|\n"
    for i, r in enumerate(results):
        desc = r.get("description", "")[:60] + "..."
        md += f"| {i+1} | `{r['id']}` | {r['title']} | {desc} | {r.get('structured_fields','')} |\n"
    return md


def do_vector_search_demo(query_text: str, top_k: int, threshold: float = 0.75):
    """
    纯向量语义搜索。
    将输入文本转为向量，在Milvus中检索最相似的记录，按阈值区分高/低置信。

    参数:
        query_text: 要搜索的文本
        top_k: 返回前N条
        threshold: 相似度阈值
    返回:
        带相似度的Markdown结果表格
    """
    if not query_text.strip():
        return "请输入搜索文本"

    log.info("向量语义搜索: text=%s, top_k=%d, threshold=%.2f", query_text[:40], top_k, threshold)
    try:
        t0 = time.time()
        query_emb = get_embedding(query_text)
        embed_time = round(time.time() - t0, 2)

        t1 = time.time()
        results = milvus_client.search(
            collection_name=COLLECTION_NAME,
            data=[query_emb],
            limit=int(top_k),
            output_fields=["id", "title", "description", "structured_fields"],
            search_params={"metric_type": "COSINE"},
        )
        search_time = round(time.time() - t1, 3)
    except Exception as e:
        return f"**搜索失败**: `{e}`"

    # 按阈值分组
    high = [h for h in results[0] if h["distance"] >= threshold]
    low = [h for h in results[0] if h["distance"] < threshold]

    md = f"**搜索文本**: {query_text[:100]}\n\n"
    md += f"**相似度阈值**: {threshold:.0%} | **Embedding耗时**: {embed_time}s | **Milvus检索耗时**: {search_time}s\n\n"
    md += f"**结果**: {len(high)} 条高置信(>={threshold:.0%}) + {len(low)} 条低置信\n\n"

    if not results[0]:
        md += "> 没有匹配结果\n"
        return md

    if high:
        md += f"### 高置信匹配（相似度 >= {threshold:.0%}）\n\n"
        md += "| # | 相似度 | ID | 标题 | 描述(前60字) | 结构化字段 |\n"
        md += "|---|--------|-----|------|-------------|------------|\n"
        for i, hit in enumerate(high):
            e = hit["entity"]
            desc = e.get("description", "")[:60] + "..."
            md += f"| {i+1} | **{hit['distance']:.4f}** | `{e['id']}` | {e['title']} | {desc} | {e.get('structured_fields','')} |\n"

    if low:
        md += f"\n<details><summary>低置信结果（相似度 < {threshold:.0%}，共{len(low)}条，仅参考）</summary>\n\n"
        md += "| # | 相似度 | ID | 标题 |\n"
        md += "|---|--------|-----|------|\n"
        for i, hit in enumerate(low):
            e = hit["entity"]
            md += f"| {i+1} | ~~{hit['distance']:.4f}~~ | `{e['id']}` | {e['title']} |\n"
        md += "\n</details>\n"
    return md


def do_hybrid_search_demo(query_text: str, filter_expr: str, top_k: int):
    """
    混合搜索（向量搜索 + 条件过滤）。
    先按filter缩小范围，再在范围内做向量相似度检索。

    参数:
        query_text: 要搜索的文本
        filter_expr: Milvus过滤表达式
        top_k: 返回前N条
    返回:
        带相似度和过滤条件的Markdown结果表格
    """
    if not query_text.strip():
        return "请输入搜索文本"

    log.info("混合搜索: text=%s, filter=%s, top_k=%d", query_text[:40], filter_expr, top_k)
    try:
        t0 = time.time()
        query_emb = get_embedding(query_text)
        embed_time = round(time.time() - t0, 2)

        search_kwargs = {
            "collection_name": COLLECTION_NAME,
            "data": [query_emb],
            "limit": int(top_k),
            "output_fields": ["id", "title", "description", "structured_fields"],
            "search_params": {"metric_type": "COSINE"},
        }
        if filter_expr.strip():
            search_kwargs["filter"] = filter_expr.strip()

        t1 = time.time()
        results = milvus_client.search(**search_kwargs)
        search_time = round(time.time() - t1, 3)
    except Exception as e:
        return f"**搜索失败**: `{e}`"

    md = f"**搜索文本**: {query_text[:100]}\n\n"
    md += f"**过滤条件**: `{filter_expr.strip() or '(无过滤)'}`\n\n"
    md += f"**Embedding耗时**: {embed_time}s | **Milvus检索耗时**: {search_time}s | **返回**: {len(results[0])} 条\n\n"

    if not results[0]:
        md += "> 没有匹配结果（可能是过滤条件太严，范围内无数据）\n"
        return md

    md += "| # | 相似度 | ID | 标题 | 描述(前60字) | 结构化字段 |\n"
    md += "|---|--------|-----|------|-------------|------------|\n"
    for i, hit in enumerate(results[0]):
        e = hit["entity"]
        desc = e.get("description", "")[:60] + "..."
        sim = hit["distance"]
        sim_str = f"**{sim:.4f}**" if sim >= 0.75 else f"~~{sim:.4f}~~"
        md += f"| {i+1} | {sim_str} | `{e['id']}` | {e['title']} | {desc} | {e.get('structured_fields','')} |\n"
    return md


# ==================== 自我迭代增强匹配 ====================

# 学习记录（记录每次用户反馈添加的需求）
learning_records = []


def feedback_add_to_kb(req_id, title, description, structured_fields, original_query):
    """
    用户反馈"未匹配"后，将新需求添加到知识库。
    添加成功后自动用原始搜索词重新搜索，验证闭环效果。
    """
    if not req_id.strip() or not title.strip() or not description.strip():
        return "请填写ID、标题和描述", ""

    log.info("自我学习: 用户添加新标准需求 %s - %s", req_id.strip(), title.strip())

    # 向量化并入库
    source_text = f"{title}\n{description}"
    t0 = time.time()
    emb = get_embedding(source_text)
    embed_time = round(time.time() - t0, 2)

    milvus_client.insert(
        collection_name=COLLECTION_NAME,
        data=[{
            "id": req_id.strip(),
            "vector": emb,
            "title": title.strip(),
            "description": description.strip()[:4000],
            "structured_fields": structured_fields.strip() if structured_fields else "",
            "source_text": source_text[:4000],
        }],
    )

    # 记录到入库日志
    ingest_log.append({
        "step": len(ingest_log) + 1,
        "id": req_id.strip(),
        "title": title.strip(),
        "source_text_len": len(source_text),
        "vector_dim": len(emb),
        "vector_preview": [round(v, 6) for v in emb[:8]],
        "embed_time_sec": embed_time,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    })

    # 记录学习记录
    learning_records.append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "req_id": req_id.strip(),
        "title": title.strip(),
        "original_query": original_query.strip() if original_query else "",
        "description_preview": description.strip()[:80],
    })

    result = f"**入库成功!**\n\n"
    result += f"- ID: `{req_id.strip()}`\n"
    result += f"- 标题: {title.strip()}\n"
    result += f"- 向量维度: {len(emb)} 维\n"
    result += f"- Embedding耗时: {embed_time} 秒\n\n"

    # 用原始搜索词重新搜索，验证闭环
    verify = ""
    if original_query and original_query.strip():
        log.info("验证闭环: 用原始搜索词 '%s' 重新搜索...", original_query.strip()[:40])
        try:
            matches = search_similar(original_query.strip(), top_k=5)
            verify = f"### 验证结果：用原始搜索词重新搜索\n\n"
            verify += f"**搜索词**: {original_query.strip()[:100]}\n\n"
            found_new = False
            verify += "| # | 相似度 | ID | 标题 |\n"
            verify += "|---|--------|-----|------|\n"
            for i, m in enumerate(matches):
                marker = " **<-- 新增**" if m["id"] == req_id.strip() else ""
                if m["id"] == req_id.strip():
                    found_new = True
                verify += f"| {i+1} | **{m['similarity']:.4f}** | `{m['id']}` | {m['title']}{marker} |\n"

            if found_new:
                verify += f"\n> **闭环验证成功!** 刚添加的 `{req_id.strip()}` 已经能被搜索到了。\n"
            else:
                verify += f"\n> 新需求已入库，但在当前Top5中未出现（可能相似度排名靠后，可增大TopK查看）。\n"
        except Exception as e:
            verify = f"验证搜索失败: {e}"

    return result, verify


def get_learning_records():
    """获取学习记录"""
    if not learning_records:
        return "暂无学习记录。当用户在匹配结果不满意时添加新标准需求后，记录会显示在这里。"

    md = f"## 系统学习记录\n\n"
    md += f"**总计学习**: {len(learning_records)} 条用户反馈\n\n"
    md += "| # | 时间 | 需求ID | 标题 | 原始搜索词 |\n"
    md += "|---|------|--------|------|----------|\n"
    for i, r in enumerate(reversed(learning_records)):
        md += f"| {i+1} | {r['time']} | `{r['req_id']}` | {r['title']} | {r['original_query'][:40] or '-'} |\n"
    return md


# ==================== 同义表达调教 ====================

# 调教记录
tuning_records = []


def analyze_tuning(user_input: str):
    """
    第一步+第二步：搜索候选规则 + LLM分析哪些规则应该被更新。
    返回: (分析结果Markdown, 搜索前的相似度JSON字符串)
    """
    if not user_input.strip():
        return "请输入用户的需求表达", ""

    log.info("调教分析: 用户输入=%s", user_input.strip()[:60])

    # 搜索候选规则
    matches = search_similar(user_input.strip(), top_k=5)
    if not matches:
        return "未找到任何候选规则", ""

    # 记录调教前的相似度（用于验证对比）
    before_scores = json.dumps({m["id"]: m["similarity"] for m in matches}, ensure_ascii=False)

    # 构造LLM分析的prompt
    rules_text = ""
    for m in matches:
        rules_text += f"[{m['id']}] {m['title']}（相似度: {m['similarity']:.4f}）\n"
        rules_text += f"  描述: {m['description']}\n"
        rules_text += f"  结构化字段: {m['structured_fields']}\n\n"

    prompt = f"""你是一个规则匹配与调教专家。

用户输入了一条需求描述，系统从规则库中检索到了多条候选规则。
请分析：用户的描述应该关联到哪些规则？

**重要约束**：
- 单位必须一致才能关联（字节≠KB≠MB，ms≠s，等等）
- 参数类型必须一致（文件大小≠内存大小，重传时间≠响应时间）
- 数值必须匹配或兼容

**用户输入：**
{user_input.strip()}

**候选规则：**
{rules_text}

请按以下JSON格式输出（不要输出其他内容）：
```json
{{
  "analysis": [
    {{
      "rule_id": "规则ID",
      "rule_title": "规则标题",
      "should_update": true或false,
      "reason": "判断理由（单位是否一致、参数是否匹配等）",
      "synonym_old": "规则中的原始表达（如<=1450）",
      "synonym_new": "用户的等价表达（如不超过1450）"
    }}
  ]
}}
```"""

    log.info("调用LLM分析调教方案...")
    t0 = time.time()
    resp = client_zhipu.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    llm_time = round(time.time() - t0, 2)
    raw_output = resp.choices[0].message.content
    log.info("LLM分析完成, 耗时%.2fs", llm_time)

    # 解析LLM输出
    try:
        # 提取JSON部分
        json_str = raw_output
        if "```json" in json_str:
            json_str = json_str.split("```json")[1].split("```")[0]
        elif "```" in json_str:
            json_str = json_str.split("```")[1].split("```")[0]
        result = json.loads(json_str.strip())
    except Exception as e:
        log.warning("LLM输出解析失败: %s", e)
        return f"**LLM分析结果（原始输出）：**\n\n{raw_output}\n\n解析失败: {e}", before_scores

    # 格式化展示
    md = f"**用户输入**: {user_input.strip()}\n\n"
    md += f"**LLM分析耗时**: {llm_time}s\n\n"
    md += "---\n\n"
    md += "### AI分析结果\n\n"

    for item in result.get("analysis", []):
        if item.get("should_update"):
            md += f"**{item['rule_id']}**: {item.get('rule_title', '')}\n"
            md += f"- 判断: **应更新**\n"
            md += f"- 理由: {item.get('reason', '')}\n"
            md += f"- 同义映射: `{item.get('synonym_old', '')}` = `{item.get('synonym_new', '')}`\n\n"
        else:
            md += f"~~{item['rule_id']}~~: {item.get('rule_title', '')}\n"
            md += f"- 判断: **不更新**\n"
            md += f"- 理由: {item.get('reason', '')}\n\n"

    # 把分析结果也存到JSON字符串里，供下一步使用
    analysis_json = json.dumps(result, ensure_ascii=False)

    return md, before_scores, analysis_json


def apply_tuning(user_input: str, before_scores_json: str, analysis_json: str):
    """
    第三步+验证：根据LLM分析结果更新规则，然后验证效果。
    """
    if not analysis_json:
        return "请先点击'分析'获取调教方案"

    try:
        analysis = json.loads(analysis_json)
        before_scores = json.loads(before_scores_json) if before_scores_json else {}
    except Exception as e:
        return f"数据解析失败: {e}"

    updates = [item for item in analysis.get("analysis", []) if item.get("should_update")]
    if not updates:
        return "没有需要更新的规则"

    md = "### 执行调教更新\n\n"

    for item in updates:
        rule_id = item["rule_id"]
        synonym_new = item.get("synonym_new", "")
        synonym_old = item.get("synonym_old", "")

        if not synonym_new:
            md += f"**{rule_id}**: 未提取到同义表达，跳过\n\n"
            continue

        # 从Milvus查出当前规则
        try:
            rows = milvus_client.query(
                collection_name=COLLECTION_NAME,
                filter=f'id == "{rule_id}"',
                output_fields=["id", "title", "description", "structured_fields", "source_text"],
                limit=1,
            )
        except Exception as e:
            md += f"**{rule_id}**: 查询失败 {e}\n\n"
            continue

        if not rows:
            md += f"**{rule_id}**: 未找到该规则\n\n"
            continue

        row = rows[0]
        old_desc = row["description"]

        # 追加同义表达（用 || 分隔）
        # 在原始表达后面追加，如: "<=1450" → "<=1450 || 不超过1450"
        if synonym_old and synonym_old in old_desc:
            new_desc = old_desc.replace(synonym_old, f"{synonym_old} || {synonym_new}")
        else:
            new_desc = f"{old_desc}\n同义表达: {synonym_new}"

        md += f"**{rule_id}** — {row['title']}\n"
        md += f"- 旧描述: `{old_desc}`\n"
        md += f"- 新描述: `{new_desc}`\n"

        # 重新向量化
        new_source = f"{row['title']}\n{new_desc}"
        t0 = time.time()
        new_emb = get_embedding(new_source)
        emb_time = round(time.time() - t0, 2)

        # 删除旧记录 + 插入新记录（Milvus不支持原地更新向量，需要delete+insert）
        milvus_client.delete(collection_name=COLLECTION_NAME, filter=f'id == "{rule_id}"')
        milvus_client.insert(
            collection_name=COLLECTION_NAME,
            data=[{
                "id": rule_id,
                "vector": new_emb,
                "title": row["title"],
                "description": new_desc[:4000],
                "structured_fields": row.get("structured_fields", ""),
                "source_text": new_source[:4000],
            }],
        )

        md += f"- 重新向量化耗时: {emb_time}s\n"
        md += f"- Milvus已更新\n\n"

        # 记录调教日志
        learning_records.append({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "req_id": rule_id,
            "title": f"[调教] {row['title']}",
            "original_query": user_input.strip()[:80] if user_input else "",
            "description_preview": f"{synonym_old} → {synonym_old} || {synonym_new}",
        })
        tuning_records.append({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "rule_id": rule_id,
            "rule_title": row["title"],
            "user_input": user_input.strip()[:80],
            "old_desc": old_desc,
            "new_desc": new_desc,
            "synonym": f"{synonym_old} = {synonym_new}",
        })

    # 验证：用原始输入重新搜索，对比前后相似度
    md += "---\n\n### 验证：调教前后对比\n\n"
    if user_input and user_input.strip():
        after_matches = search_similar(user_input.strip(), top_k=5)
        md += f"**搜索词**: {user_input.strip()[:100]}\n\n"
        md += "| 规则ID | 标题 | 调教前 | 调教后 | 变化 |\n"
        md += "|--------|------|--------|--------|------|\n"
        for m in after_matches:
            before = before_scores.get(m["id"], "-")
            after = m["similarity"]
            if isinstance(before, (int, float)):
                diff = after - before
                if diff > 0.01:
                    change = f"**+{diff:.4f}**"
                elif diff < -0.01:
                    change = f"{diff:.4f}"
                else:
                    change = "不变"
                md += f"| `{m['id']}` | {m['title']} | {before:.4f} | **{after:.4f}** | {change} |\n"
            else:
                md += f"| `{m['id']}` | {m['title']} | {before} | **{after:.4f}** | 新出现 |\n"

    return md


# ==================== Gradio UI 构建 ====================
# 使用Gradio的Blocks布局

demo = gr.Blocks(title="禾赛需求智能匹配系统")

with demo:
    gr.Markdown("# 禾赛需求智能匹配系统")
    gr.Markdown("新需求输入 → 语义匹配标准需求库 → 返回匹配ID + 匹配理由")

    with gr.Tabs():

        # ==================== Tab 1: 需求匹配（核心功能） ====================
        with gr.TabItem("需求匹配"):
            with gr.Row():
                # 左侧：输入区域
                with gr.Column(scale=1):
                    gr.Markdown("### 新需求输入")
                    # 多行文本框，预填了样本数据方便演示
                    input_text = gr.Textbox(
                        label="新需求内容",
                        placeholder="粘贴新需求文档内容...",
                        lines=12,
                        value=SAMPLE_NEW_REQUIREMENT,  # 预填禾赛真实样本数据
                    )
                    with gr.Row():
                        # 返回匹配数量滑块（3~10条）
                        top_k = gr.Slider(minimum=3, maximum=10, value=5, step=1, label="返回匹配数量")
                        # 相似度阈值滑块（0.5~0.95），低于此值的结果折叠显示
                        threshold = gr.Slider(minimum=0.5, maximum=0.95, value=0.75, step=0.05, label="相似度阈值（低于此值折叠显示）")
                    with gr.Row():
                        # 两个按钮：自动匹配（模拟新需求导入时自动触发）和手动重新匹配
                        btn_auto = gr.Button("自动匹配", variant="primary", size="lg")
                        btn_manual = gr.Button("手动重新匹配", variant="secondary", size="lg")

                # 右侧：匹配结果展示区域
                with gr.Column(scale=1):
                    gr.Markdown("### 通用需求库匹配结果")
                    lib_output = gr.Markdown()

            gr.Markdown("---")
            gr.Markdown("### AI 语义匹配分析")
            analysis_output = gr.Markdown()  # LLM生成的匹配分析报告

            gr.Markdown("---")
            gr.Markdown("### 匹配历史记录")
            history_output = gr.Markdown()   # 每次匹配的历史记录表格

            # 绑定按钮点击事件 → 调用do_match函数
            # lambda将UI组件的值传给do_match，同时附带触发类型标识
            btn_auto.click(
                fn=lambda text, k, t: do_match(text, k, t, "自动"),
                inputs=[input_text, top_k, threshold],
                outputs=[lib_output, analysis_output, history_output],
            )
            btn_manual.click(
                fn=lambda text, k, t: do_match(text, k, t, "手动"),
                inputs=[input_text, top_k, threshold],
                outputs=[lib_output, analysis_output, history_output],
            )

            # ---- 自我迭代学习区域 ----
            gr.Markdown("---")
            gr.Markdown("### 匹配结果不满意？帮助系统学习")
            gr.Markdown("将此需求添加到标准需求库，**下次搜索同类需求就能匹配到**（自我迭代增强）")

            with gr.Row():
                fb_id = gr.Textbox(label="需求ID", placeholder="如: R-NEW-001（自动生成或手动填写）", scale=1)
                fb_title = gr.Textbox(label="标题", placeholder="输入标准需求标题", scale=2)
            fb_desc = gr.Textbox(label="描述（可基于上方输入内容修改完善）", placeholder="标准需求的完整描述...", lines=3)
            fb_fields = gr.Textbox(label="结构化字段（可选）", placeholder="如: 协议层=TCP；模块=超时重传；约束级别=必须")
            fb_query = gr.Textbox(label="原始搜索词（用于验证闭环，会自动填入）", interactive=False)

            with gr.Row():
                btn_fb_prefill = gr.Button("从上方输入预填", variant="secondary")
                btn_fb_add = gr.Button("添加到标准需求库并验证", variant="primary", size="lg")

            fb_result = gr.Markdown()
            fb_verify = gr.Markdown()

            # 预填按钮：从上方输入框提取内容自动填入
            def prefill_feedback(input_text_val):
                import hashlib
                # 自动生成ID
                auto_id = f"R-FB-{hashlib.md5(input_text_val.encode()).hexdigest()[:4].upper()}"
                # 取第一行作为标题，其余作为描述
                lines = input_text_val.strip().split('\n')
                title = lines[0][:100] if lines else ""
                desc = input_text_val.strip()
                return auto_id, title, desc, input_text_val.strip()

            btn_fb_prefill.click(
                fn=prefill_feedback,
                inputs=[input_text],
                outputs=[fb_id, fb_title, fb_desc, fb_query],
            )

            btn_fb_add.click(
                fn=feedback_add_to_kb,
                inputs=[fb_id, fb_title, fb_desc, fb_fields, fb_query],
                outputs=[fb_result, fb_verify],
            )

        # ==================== Tab 2: 知识库管理（展示入库过程） ====================
        with gr.TabItem("知识库管理（向量入库过程）"):
            gr.Markdown("### 向量化入库全过程展示")
            gr.Markdown("每条需求经过：**原始文本 → 智谱AI Embedding → 向量(2048维) → 存入Milvus**")

            # 查看启动时的批量入库日志
            btn_show_log = gr.Button("查看入库过程日志", variant="primary")
            ingest_log_output = gr.Markdown()
            btn_show_log.click(fn=get_ingest_log_display, outputs=[ingest_log_output])

            gr.Markdown("---")
            gr.Markdown("### 手动添加需求到知识库（演示入库流程）")
            # 手动添加表单：填写ID、标题、描述、结构化字段后点击入库
            with gr.Row():
                add_id = gr.Textbox(label="需求ID", placeholder="如: R-NEW-001")
                add_title = gr.Textbox(label="标题", placeholder="如: 新增xxx功能需求")
            add_desc = gr.Textbox(label="描述", placeholder="需求详细描述...", lines=4)
            add_fields = gr.Textbox(label="结构化字段（可选）", placeholder="如: 协议层=TCP；模块=xxx")
            btn_add = gr.Button("向量化并入库", variant="primary")
            add_result = gr.Markdown()
            btn_add.click(
                fn=add_single_requirement,
                inputs=[add_id, add_title, add_desc, add_fields],
                outputs=[add_result],
            )

        # ==================== Tab 3: 向量库浏览（查看Milvus数据） ====================
        with gr.TabItem("向量库浏览（Milvus数据）"):
            gr.Markdown("### Milvus 向量数据库浏览器")
            gr.Markdown("查看存储在Milvus中的所有向量数据、Schema和连接信息")
            btn_browse = gr.Button("刷新数据", variant="primary")
            browse_output = gr.Markdown()
            btn_browse.click(fn=browse_vector_db, outputs=[browse_output])

        # ==================== Tab 4: 数据搜索（演示各种查询能力） ====================
        with gr.TabItem("数据搜索（演示查询）"):
            gr.Markdown("# 三种搜索能力对比演示")
            gr.Markdown("传统条件过滤 vs 向量语义搜索 vs 混合搜索 — 直观感受向量库的独有价值")

            # ---- 区域1: 条件过滤查询 ----
            gr.Markdown("---")
            gr.Markdown("## 1. 条件过滤查询（传统数据库能力）")
            gr.Markdown("按字段精确匹配/模糊匹配，和传统SQL的WHERE子句类似")

            # 预置示例按钮
            gr.Markdown("**一键填充示例:**")
            with gr.Row():
                btn_ex_all = gr.Button("查全部", size="sm")
                btn_ex_id = gr.Button("按ID查", size="sm")
                btn_ex_title = gr.Button("标题含TCP", size="sm")
                btn_ex_batch = gr.Button("批量查ID", size="sm")
                btn_ex_sf = gr.Button("UDP协议层", size="sm")
                btn_ex_combo = gr.Button("组合条件", size="sm")
                btn_ex_notfound = gr.Button("搜'报文重发'(找不到)", size="sm", variant="stop")

            filter_input = gr.Textbox(
                label="Filter表达式",
                placeholder='如: title like \"%TCP%\"  或  id == \"R-TCP-001\"  或留空查全部',
                lines=1,
            )
            btn_filter = gr.Button("执行条件查询", variant="primary")
            filter_output = gr.Markdown()

            # 预置示例点击事件
            btn_ex_all.click(fn=lambda: "", outputs=[filter_input])
            btn_ex_id.click(fn=lambda: 'id == "R-TCP-001"', outputs=[filter_input])
            btn_ex_title.click(fn=lambda: 'title like "%TCP%"', outputs=[filter_input])
            btn_ex_batch.click(fn=lambda: 'id in ["R-TCP-001", "R-TCP-002", "R-ARP-001"]', outputs=[filter_input])
            btn_ex_sf.click(fn=lambda: 'structured_fields like "%UDP%"', outputs=[filter_input])
            btn_ex_combo.click(fn=lambda: 'title like "%TCP%" and structured_fields like "%必须%"', outputs=[filter_input])
            btn_ex_notfound.click(fn=lambda: 'title like "%报文重发%"', outputs=[filter_input])

            btn_filter.click(fn=do_filter_query, inputs=[filter_input], outputs=[filter_output])

            # ---- 区域2: 向量语义搜索 ----
            gr.Markdown("---")
            gr.Markdown("## 2. 向量语义搜索（向量库独有能力）")
            gr.Markdown("输入任意文本，AI将其转为向量，按**语义相似度**检索 — 用词不同也能找到")

            gr.Markdown("**一键填充示例:**")
            with gr.Row():
                btn_vs_retrans = gr.Button("报文重发机制", size="sm", variant="primary")
                btn_vs_timeout = gr.Button("超时后数据包重新发送", size="sm")
                btn_vs_arp = gr.Button("局域网设备地址解析", size="sm")
                btn_vs_security = gr.Button("通信数据加密保护", size="sm")

            with gr.Row():
                vec_search_input = gr.Textbox(
                    label="搜索文本",
                    placeholder="输入任意需求描述文本...",
                    lines=2,
                    scale=4,
                )
                vec_search_k = gr.Slider(minimum=3, maximum=10, value=5, step=1, label="Top K", scale=1)
                vec_search_threshold = gr.Slider(minimum=0.5, maximum=0.95, value=0.75, step=0.05, label="相似度阈值", scale=1)
            btn_vec_search = gr.Button("执行向量语义搜索", variant="primary")
            vec_search_output = gr.Markdown()

            # 预置示例
            btn_vs_retrans.click(fn=lambda: "报文重发机制", outputs=[vec_search_input])
            btn_vs_timeout.click(fn=lambda: "超时后数据包重新发送", outputs=[vec_search_input])
            btn_vs_arp.click(fn=lambda: "局域网设备地址解析", outputs=[vec_search_input])
            btn_vs_security.click(fn=lambda: "通信数据加密保护", outputs=[vec_search_input])

            btn_vec_search.click(
                fn=do_vector_search_demo,
                inputs=[vec_search_input, vec_search_k, vec_search_threshold],
                outputs=[vec_search_output],
            )

            # ---- 区域3: 混合搜索 ----
            gr.Markdown("---")
            gr.Markdown("## 3. 混合搜索（向量 + 条件过滤）")
            gr.Markdown("先按条件**缩小范围**，再在范围内做语义搜索 — 兼顾精度和效率")

            gr.Markdown("**一键填充示例:**")
            with gr.Row():
                btn_hy_tcp = gr.Button("在TCP需求中搜'报文重发'", size="sm", variant="primary")
                btn_hy_must = gr.Button("在'必须'级别中搜'超时机制'", size="sm")

            with gr.Row():
                hybrid_text = gr.Textbox(label="搜索文本", placeholder="输入需求描述...", lines=2, scale=3)
                hybrid_filter = gr.Textbox(label="过滤条件", placeholder='如: structured_fields like \"%TCP%\"', lines=2, scale=3)
                hybrid_k = gr.Slider(minimum=3, maximum=10, value=5, step=1, label="Top K", scale=1)
            btn_hybrid = gr.Button("执行混合搜索", variant="primary")
            hybrid_output = gr.Markdown()

            # 预置示例
            btn_hy_tcp.click(
                fn=lambda: ("报文重发机制", 'structured_fields like "%TCP%"'),
                outputs=[hybrid_text, hybrid_filter],
            )
            btn_hy_must.click(
                fn=lambda: ("超时机制", 'structured_fields like "%必须%"'),
                outputs=[hybrid_text, hybrid_filter],
            )

            btn_hybrid.click(
                fn=do_hybrid_search_demo,
                inputs=[hybrid_text, hybrid_filter, hybrid_k],
                outputs=[hybrid_output],
            )

            # ---- 对比说明 ----
            gr.Markdown("---")
            gr.Markdown("""## 三种搜索对比

| 搜索方式 | 原理 | 优势 | 局限 | 适用场景 |
|---------|------|------|------|---------|
| **条件过滤** | 按字段精确/模糊匹配 | 精确、可控 | 依赖用词一致，搜不到同义词 | 按ID查、按分类筛选 |
| **向量语义搜索** | 文本→向量→余弦距离 | 语义理解，用词不同也能找到 | 全库扫描，无法精确限定范围 | 新需求匹配、相似需求发现 |
| **混合搜索** | 先过滤缩小范围，再语义搜索 | 精度+语义，兼顾两者 | 需要合理设置过滤条件 | **生产环境推荐方式** |

""")

        # ==================== Tab 5: 向量化工具 ====================
        with gr.TabItem("向量化工具"):
            gr.Markdown("# 文本向量化工具")
            gr.Markdown("输入任意文本，调用智谱AI embedding-3模型，输出2048维向量值")

            gr.Markdown("**快捷示例:**")
            with gr.Row():
                btn_emb_ex1 = gr.Button("报文重发机制", size="sm")
                btn_emb_ex2 = gr.Button("TCP超时重传", size="sm")
                btn_emb_ex3 = gr.Button("ARP缓存老化", size="sm")
                btn_emb_ex4 = gr.Button("Hello World", size="sm")

            emb_input = gr.Textbox(
                label="输入文本",
                placeholder="输入任意中文、英文或混合文本...",
                lines=3,
                value="报文重发机制",
            )
            btn_emb = gr.Button("生成向量", variant="primary", size="lg")
            emb_output = gr.Markdown()
            emb_raw = gr.Textbox(label="完整向量值（2048维，可复制）", lines=8, interactive=False)

            btn_emb_ex1.click(fn=lambda: "报文重发机制", outputs=[emb_input])
            btn_emb_ex2.click(fn=lambda: "TCP超时重传", outputs=[emb_input])
            btn_emb_ex3.click(fn=lambda: "ARP缓存老化", outputs=[emb_input])
            btn_emb_ex4.click(fn=lambda: "Hello World", outputs=[emb_input])

            def do_embedding_demo(text):
                if not text.strip():
                    return "请输入文本", ""
                t0 = time.time()
                vec = get_embedding(text)
                elapsed = round(time.time() - t0, 2)

                md = f"**输入文本**: {text}\n\n"
                md += f"**文本长度**: {len(text)} 字符\n\n"
                md += f"**模型**: 智谱AI `{EMBEDDING_MODEL}`\n\n"
                md += f"**输出维度**: {len(vec)} 维\n\n"
                md += f"**耗时**: {elapsed} 秒\n\n"
                md += "---\n\n"
                md += "**向量预览（前20维）**:\n\n"
                md += "| 维度 | 值 |\n|------|------|\n"
                for i in range(min(20, len(vec))):
                    md += f"| [{i}] | {vec[i]:.10f} |\n"
                md += f"| ... | (共{len(vec)}维) |\n"

                # 完整向量值，JSON格式，方便复制
                raw = json.dumps(vec, ensure_ascii=False)

                return md, raw

            btn_emb.click(fn=do_embedding_demo, inputs=[emb_input], outputs=[emb_output, emb_raw])

        # ==================== Tab 6: 学习记录 ====================
        with gr.TabItem("学习记录"):
            gr.Markdown("# 系统自我学习记录")
            gr.Markdown("展示所有通过用户反馈添加到标准需求库的需求，体现系统的**自我迭代增强**能力")
            btn_refresh_lr = gr.Button("刷新记录", variant="primary")
            lr_output = gr.Markdown()
            btn_refresh_lr.click(fn=get_learning_records, outputs=[lr_output])

        # ==================== Tab 7: 规则调教 ====================
        with gr.TabItem("规则调教"):
            gr.Markdown("# 同义表达调教（教系统理解不同说法）")
            gr.Markdown("当用户的表达和规则库中的描述不一致时，通过AI调教让系统学会同义映射")
            gr.Markdown("> 示例：用户说"不超过1450字节"，规则库里写的是"<=1450；单位：字节"——调教后系统知道它们是同一个意思")

            # 预置示例
            gr.Markdown("**快捷示例:**")
            with gr.Row():
                btn_tune_ex1 = gr.Button("文件大小不超过1450字节", size="sm", variant="primary")
                btn_tune_ex2 = gr.Button("报文重发机制", size="sm")

            tune_input = gr.Textbox(
                label="第一步：输入用户的需求表达",
                placeholder="输入一个和规则库描述不一致的表达...",
                lines=2,
                value="文件大小不超过1450字节",
            )
            btn_analyze = gr.Button("分析（AI判断哪些规则应该更新）", variant="primary", size="lg")
            tune_analysis = gr.Markdown()
            tune_before = gr.Textbox(visible=False)  # 隐藏字段：调教前相似度
            tune_result_json = gr.Textbox(visible=False)  # 隐藏字段：LLM分析结果JSON

            btn_tune_ex1.click(fn=lambda: "文件大小不超过1450字节", outputs=[tune_input])
            btn_tune_ex2.click(fn=lambda: "报文重发机制", outputs=[tune_input])

            btn_analyze.click(
                fn=analyze_tuning,
                inputs=[tune_input],
                outputs=[tune_analysis, tune_before, tune_result_json],
            )

            gr.Markdown("---")
            btn_apply = gr.Button("第二步：确认调教并更新规则", variant="primary", size="lg")
            tune_apply_result = gr.Markdown()

            btn_apply.click(
                fn=apply_tuning,
                inputs=[tune_input, tune_before, tune_result_json],
                outputs=[tune_apply_result],
            )


# ==================== 启动入口 ====================
if __name__ == "__main__":
    # 第一步：初始化知识库（向量化20条模拟数据并存入Milvus，约30-60秒）
    log.info("开始知识库初始化（需调用%d次Embedding API，预计30-60秒）...", len(STANDARD_REQUIREMENTS))
    t_total = time.time()
    init_knowledge_base()
    log.info("知识库初始化总耗时: %.1f秒", time.time() - t_total)
    log.info("")
    # 第二步：启动Gradio Web服务
    log.info("=" * 50)
    log.info("启动Gradio Web服务...")
    log.info("  Demo界面: http://localhost:7860")
    log.info("  Attu管理: http://localhost:8000")
    log.info("=" * 50)
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
