"""
智能路由分发机制 (Routing)
包含通过大模型结构化输出的逻辑路由，以及通过向量相似度的极速语义路由。

本脚本为完整可独立运行示例！
运行前请确保配置了环境变量：export OPENAI_API_KEY="sk-..."
"""

import os
from typing import Literal, Optional
import datetime
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.utils.math import cosine_similarity
import numpy as np

# ==========================================
# 机制 1: Logical Routing (逻辑/结构化路由)
# ==========================================
def logical_routing_example():
    print("\n--- 运行策略 1: Logical Routing (逻辑路由) ---")
    # 定义 Pydantic 模型，强制大模型输出特定格式
    class TutorialSearch(BaseModel): 
        """Search over a database of tutorial videos about a software library.""" 
        content_search: str = Field(..., description="Similarity search query applied to video transcripts.") 
        title_search: str = Field(..., description="Alternate version of the content search query to apply to video titles.") 
        min_view_count: Optional[int] = Field(None, description="Minimum view count filter, inclusive.") 
        earliest_publish_date: Optional[datetime.date] = Field(None, description="Earliest publish date filter, inclusive.") 

    system = """You are an expert at converting user questions into database queries. 
    You have access to a database of tutorial videos about a software library for building LLM-powered applications. 
    Given a question, return a database query optimized to retrieve the most relevant results.""" 
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system), 
        ("human", "{question}")
    ]) 
    
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0) 
    # 绑定工具，强制输出结构化 JSON
    structured_llm = llm.with_structured_output(TutorialSearch) 
    
    query_analyzer = prompt | structured_llm
    
    # 示例提问
    question = "找一些关于 LangChain RAG 的教程，播放量超过 10000 的，2023年之后的"
    print(f"用户提问: {question}")
    
    result = query_analyzer.invoke({"question": question})
    print(f"路由输出的结构化查询表单 (Pydantic Object):\n{result}")


# ==========================================
# 机制 2: Semantic Routing (语义路由)
# ==========================================
def semantic_routing_example():
    print("\n--- 运行策略 2: Semantic Routing (语义极速路由) ---")
    # 定义两个不同“专家”的人设模板
    physics_template = """You are a very smart physics professor. 
    You are great at answering questions about physics in a concise and easy way to understand manner. 
    Here is a question: 
    {query}""" 
    
    math_template = """You are a very good mathematician. You are great at answering math questions. 
    You are able to break down hard problems into their component parts. 
    Here is a question: 
    {query}""" 
    
    embeddings = OpenAIEmbeddings() 
    prompt_templates = [physics_template, math_template] 
    prompt_embeddings = embeddings.embed_documents(prompt_templates) 
    
    def prompt_router(input_dict): 
        query_text = input_dict["query"]
        query_embedding = embeddings.embed_query(query_text) 
        
        # 计算相似度并找出得分最高的模板
        similarity = cosine_similarity([query_embedding], prompt_embeddings)[0] 
        most_similar_index = np.argmax(similarity)
        most_similar_template = prompt_templates[most_similar_index] 
        
        route_name = "MATH (数学专家)" if most_similar_template == math_template else "PHYSICS (物理专家)"
        print(f">> 向量相似度判定，路由分发结果: {route_name}") 
        return PromptTemplate.from_template(most_similar_template) 
         
    chain = ( 
        {"query": RunnablePassthrough()} 
        | RunnableLambda(prompt_router) 
        | ChatOpenAI(temperature=0) 
        | StrOutputParser() 
    ) 
    
    # 示例调用
    question = "What is a black hole?"
    print(f"用户提问: {question}")
    answer = chain.invoke(question)
    print(f"专属专家回答:\n{answer}")

def main():
    if not os.environ.get("OPENAI_API_KEY"):
        print("【提示】未检测到 OPENAI_API_KEY，为了避免报错，已跳过真实 LLM 请求演示。")
        print("请运行: export OPENAI_API_KEY='your-key' 后重试。")
        return

    logical_routing_example()
    semantic_routing_example()

if __name__ == "__main__":
    main()