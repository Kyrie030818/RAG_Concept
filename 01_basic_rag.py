import os
import bs4
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 确保配置了 OPENAI_API_KEY
# os.environ["OPENAI_API_KEY"] = "sk-..."

def main():
    print("=== 1. Indexing: 抓取与加载网页 ===")
    loader = WebBaseLoader(
        web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
        bs_kwargs=dict(
            parse_only=bs4.SoupStrainer(
                class_=("post-content", "post-title", "post-header")
            )
        ),
    )
    blog_docs = loader.load()
    print(f"成功加载网页，获得文档数量: {len(blog_docs)}")

    print("\n=== 2. Splitting: 文本拆分 ===")
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=300,
        chunk_overlap=50
    )
    splits = text_splitter.split_documents(blog_docs)
    print(f"成功拆分为 {len(splits)} 个 Text Chunks")

    print("\n=== 3. Vectorization: 向量化并存入 Chroma ===")
    # 这里使用 OpenAI 的 embedding 模型
    # 如果没有 API Key 且只想在本地测试，可以换成 HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=OpenAIEmbeddings()
    )

    print("\n=== 4. Retrieval: 创建检索器 ===")
    # k=4 表示每次检索返回最相关的 4 个片段
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    print("\n=== 5. Generation: 组装 RAG 问答链 ===")
    template = """Answer the question based only on the following context: 
    {context} 
    
    Question: {question} 
    """
    prompt = ChatPromptTemplate.from_template(template)
    
    # temperature=0 保证大模型回答的严谨性，不随意发散
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
    
    # 构建 LCEL 链
    from operator import itemgetter
    rag_chain = (
        {
            "context": itemgetter("question") | retriever,
            "question": itemgetter("question")
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    print("\n=== 6. 执行提问 ===")
    question = "What is Task Decomposition?"
    print(f"用户提问: {question}")
    
    # 如果配置了有效的 OpenAI API Key，取消下面代码的注释即可运行
    # answer = rag_chain.invoke({"question": question})
    # print(f"\nAI 回答:\n{answer}")
    print("（由于需要 OpenAI API Key，代码已准备就绪，配置 Key 后即可直接运行 invoke）")

if __name__ == "__main__":
    main()
