# Advanced RAG Tutorial 🚀

这是一个汇集了当今业界最前沿的大模型检索增强生成（RAG）核心技术的代码库。
本项目系统性地梳理了从基础 RAG 流程，到高阶检索策略（Query Expansion, HyDE, Step-Back），再到复杂架构（Routing, RAPTOR, Task Decomposition）的核心代码范例，非常适合作为学习和构建企业级 AI Agent 的脚手架。

## 📁 目录结构与内容

### `01_basic_rag.py`
**基础 RAG 全流程**：
- 使用 `WebBaseLoader` 和 `SoupStrainer` 定向抓取网页
- 使用 `RecursiveCharacterTextSplitter` 按 Token 切分长文本
- 基于 `Chroma` 和 `OpenAIEmbeddings` 构建本地向量数据库
- 组装经典的 LCEL `ChatPromptTemplate` 问答链

### `02_advanced_retrieval.py`
**高级检索策略**（解决“搜不准、搜不到”的问题）：
1. **Multi-Vector Retrieval (多向量检索)**：给长文档生成摘要，检索时搜索摘要，返回时返回原文。
2. **Multi-Query & RAG-Fusion (多查询扩展与倒数秩融合)**：把用户问题改写为 5 个同义句并行搜索，再利用 RRF 算法重新打分排序。
3. **HyDE (假设性文档嵌入)**：“用魔法打败魔法”，让大模型先盲猜一篇假文章，用假文章去向量库里搜真文章。
4. **Step-Back Prompting (退一步提示)**：抽象用户的具体问题，同时搜索“微观细节”和“宏观大局”。

### `03_routing.py`
**智能路由分发机制**（多知识库 Agent 必备）：
1. **Logical Routing (逻辑/结构化路由)**：基于 `Pydantic` 和 `with_structured_output`，让 LLM 严格输出 JSON 表单，进行精准的任务分发和元数据过滤。
2. **Semantic Routing (语义路由)**：无需消耗 LLM 的推理时间，直接通过计算输入问题与不同 Prompt 模板之间的 `Cosine Similarity` (余弦相似度)，实现毫秒级的极速路由分发。

### `04_raptor_and_decomposition.py`
**终极复杂架构**：
1. **RAPTOR (递归摘要树检索)**：对海量文本进行 UMAP/KMeans 层次化聚类，从下至上生成各级摘要，并将所有层级摊平存入数据库，解决“宏观总结性问题”无法回答的痛点。
2. **Task Decomposition (任务拆解与迭代生成)**：将复杂的终极问题拆解为多个子问题，通过大循环逐个击破，并将前一步的 Q&A 作为下一步的背景知识，实现“滚雪球”式的推理。

---

## 🛠️ 安装与运行指南

1. 克隆本项目：
   ```bash
   git clone https://github.com/your-username/advanced-rag-tutorial.git
   cd advanced-rag-tutorial
   ```

2. 安装依赖环境：
   ```bash
   pip install -r requirements.txt
   ```

3. 配置环境变量：
   将你的 OpenAI API Key 写入环境变量：
   ```bash
   export OPENAI_API_KEY="sk-xxxxxxx..."
   ```

4. 运行示例代码：
   ```bash
   python 01_basic_rag.py
   # 根据你想学习的模块，运行对应的脚本
   ```

---
*注：本项目代码高度提炼了 LangChain 的核心语法，去除了冗余代码，并修正了常见的语法错误（如全角括号、缩进、拼写等），可直接作为最佳实践片段复制到你的生产环境中。*