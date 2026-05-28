"""
高阶 RAG 架构设计 (Advanced Architecture)
包含解决“宏观问题”的 RAPTOR 架构，以及解决“复杂推导问题”的任务拆解（Task Decomposition）架构。

本脚本为完整可独立运行示例！
运行前请确保配置了环境变量：export OPENAI_API_KEY="sk-..."
"""

import os
import bs4
import pandas as pd
from operator import itemgetter
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

def setup_retriever():
    """前置步骤：抓取网页并初始化本地 Chroma 向量数据库"""
    print(">>> 正在抓取数据并初始化向量数据库...")
    loader = WebBaseLoader(
        web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
        bs_kwargs=dict(parse_only=bs4.SoupStrainer(class_=("post-content", "post-title", "post-header")))
    )
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=300, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)
    vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())
    return vectorstore.as_retriever()


# ==========================================
# 架构 1: RAPTOR (递归摘要树检索) - 概念展示版
# ==========================================
def raptor_architecture_example(docs_texts, embd_model):
    print("\n--- 运行架构 1: RAPTOR (概念展示) ---")
    print("RAPTOR 需要结合 UMAP/KMeans 进行真实的聚类计算，此处展示架构的摊平逻辑：")
    
    # 模拟底层的叶子节点
    leaf_texts = docs_texts[:5] if len(docs_texts) > 5 else docs_texts
    
    # 模拟生成的层级摘要 (Level 1, 2)
    mock_summaries = [
        "【Level 1 摘要】大语言模型代理包含了记忆、工具调用和规划三个核心模块。",
        "【Level 2 摘要】现代 AI Agent 架构综述及未来发展方向。"
    ]
    
    # 核心动作：摊平！将叶子节点和各级摘要合并
    all_texts = leaf_texts.copy() 
    all_texts.extend(mock_summaries)
    
    print(f"原始叶子节点数量: {len(leaf_texts)}")
    print(f"追加各级摘要后，总文本数量: {len(all_texts)}")
    print("最终会将这批摊平的文本存入同一个向量库中，从而实现宏观/微观的统一检索。")


# ==========================================
# 架构 2: Task Decomposition (任务拆解与迭代生成)
# ==========================================
def task_decomposition_example(retriever):
    print("\n--- 运行架构 2: Task Decomposition (任务拆解与滚雪球推理) ---")
    
    # 1. 终极打包 Prompt 模板 
    template = """Here is the question you need to answer: 
    \n --- \n {question} \n ---\n 
    
    Here is any available background question + answer pairs: 
    \n --- \n {q_a_pairs}\n --- \n 
    
    Here is additional context relevant to the question: 
    \n --- \n {context} \n --- \n 
    
    Use the above context and any background question + answer pairs to answer the question: \n{question} 
    """ 
    decomposition_prompt = ChatPromptTemplate.from_template(template) 
    
    # 2. 格式化工具函数
    def format_qa_pair(question, answer): 
        return f"Question: {question}\nAnswer: {answer}\n\n".strip()
    
    # 3. 初始化 LLM
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0) 
    
    # 4. 假设这是 LLM 对终极复杂问题拆解出的子问题列表
    questions = [
        "What are the three main components of an LLM-powered autonomous agent system?", 
        "What is Task Decomposition in the context of these components?", 
        "How do the three components work together to perform Task Decomposition?"
    ]
    
    # 5. 迭代生成循环 (滚雪球机制)
    q_a_pairs = "" 
    for i, q in enumerate(questions): 
        print(f"\n[执行步骤 {i+1}] 正在解答子问题: {q}")
        rag_chain = ( 
            {
                "context": itemgetter("question") | retriever, 
                "question": itemgetter("question"), 
                "q_a_pairs": itemgetter("q_a_pairs")
            } 
            | decomposition_prompt 
            | llm 
            | StrOutputParser()
        ) 
        
        # 拿着当前的问题(q) 和 历史累积的问答对(q_a_pairs) 触发回答
        answer = rag_chain.invoke({"question": q, "q_a_pairs": q_a_pairs}) 
        print(f"得到答案: {answer[:100]}...")
        
        # 滚雪球：追加到历史背景里
        q_a_pair = format_qa_pair(q, answer) 
        q_a_pairs = q_a_pairs + "\n---\n" + q_a_pair
        
    print("\n>>> 最终滚雪球积累的背景知识 (q_a_pairs) 如下:\n")
    print(q_a_pairs)


def main():
    if not os.environ.get("OPENAI_API_KEY"):
        print("【提示】未检测到 OPENAI_API_KEY，为了避免报错，已跳过真实 LLM 请求演示。")
        print("请运行: export OPENAI_API_KEY='your-key' 后重试。")
        return

    retriever = setup_retriever()
    
    # 提取部分纯文本传给 RAPTOR 示例
    # 这里为了演示，从 retriever 的底层 vectorstore 随便拿几条内容
    # 实际项目中这里应该是整个语料库切分后的 strings
    mock_docs = ["文本片段1", "文本片段2", "文本片段3"] 
    raptor_architecture_example(mock_docs, OpenAIEmbeddings())
    
    task_decomposition_example(retriever)

if __name__ == "__main__":
    main()