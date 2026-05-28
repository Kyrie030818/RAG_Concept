"""
高级检索策略集合 (Advanced Retrieval Strategies)
包含完整的数据获取、切分、向量化流程，可独立运行！

运行前请确保配置了环境变量：export OPENAI_API_KEY="sk-..."
"""

import os
import bs4
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.load import dumps, loads
from operator import itemgetter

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


def demo_multi_query_and_rag_fusion(retriever, question):
    """策略 1: Multi-Query & RAG-Fusion"""
    print(f"\n--- 运行策略 1: RAG-Fusion ---")
    
    template = """You are an AI language model assistant. Your task is to generate five 
    different versions of the given user question to retrieve relevant documents from a vector 
    database. By generating multiple perspectives on the user question, your goal is to help 
    the user overcome some of the limitations of the distance-based similarity search. 
    Provide these alternative questions separated by newlines. Original question:{question}""" 
    prompt_perspectives = ChatPromptTemplate.from_template(template) 
    
    generate_queries = ( 
        prompt_perspectives 
        | ChatOpenAI(temperature=0) 
        | StrOutputParser() 
        | (lambda x: x.split("\n")) 
    )

    def reciprocal_rank_fusion(results: list[list], k=60): 
        fused_scores = {} 
        for docs in results: 
            for rank, doc in enumerate(docs): 
                doc_str = dumps(doc) 
                if doc_str not in fused_scores: 
                    fused_scores[doc_str] = 0 
                fused_scores[doc_str] += 1 / (rank + 1 + k) 
        
        reranked_results = [ 
            loads(doc) 
            for doc, score in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True) 
        ] 
        return reranked_results 
    
    # 构建检索链
    retrieval_chain = generate_queries | retriever.map() | reciprocal_rank_fusion 
    
    # 结合问答
    template = """Answer the following question based on this context: 
    {context} 
    Question:{question}""" 
    prompt = ChatPromptTemplate.from_template(template) 
    
    final_rag_chain = ( 
        {"context": retrieval_chain, "question": itemgetter("question")} 
        | prompt 
        | ChatOpenAI(temperature=0) 
        | StrOutputParser() 
    ) 
    
    answer = final_rag_chain.invoke({"question": question})
    print(f"问题: {question}\n回答: {answer}")


def demo_hyde(question):
    """策略 2: HyDE (假设性文档嵌入)"""
    print(f"\n--- 运行策略 2: HyDE ---")
    template = """Please write a scientific passage to answer the question 
    Question: {question} 
    Passage:""" 
    prompt_hyde = ChatPromptTemplate.from_template(template) 
    
    generate_docs_for_retrieval = ( 
        prompt_hyde | ChatOpenAI(temperature=0) | StrOutputParser() 
    ) 
    
    hypothetical_doc = generate_docs_for_retrieval.invoke({"question": question})
    print(f"问题: {question}\nHyDE 凭空捏造的假文章用于后续搜索:\n{hypothetical_doc[:200]}...\n(后续会将此段文字传给 retriever)")


def main():
    if not os.environ.get("OPENAI_API_KEY"):
        print("【提示】未检测到 OPENAI_API_KEY，为了避免报错，已跳过真实 LLM 请求演示。")
        print("请运行: export OPENAI_API_KEY='your-key' 后重试。")
        return

    retriever = setup_retriever()
    question = "What is task decomposition for LLM agents?"
    
    demo_multi_query_and_rag_fusion(retriever, question)
    demo_hyde(question)

if __name__ == "__main__":
    main()