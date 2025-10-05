import os

from dotenv import load_dotenv
from typing import TypedDict, Annotated, Sequence
from operator import add as add_messages

from langgraph.graph import START, END, StateGraph
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage, BaseMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma


load_dotenv()

# Initialize everything
model = ChatOpenAI(model="gpt-4o", temperature=0)
embeddings = OpenAIEmbeddings(model='text-embedding-3-large')
pdf_path = "Stock_Market_Performance_2024.pdf"

# Load in the pdf
pdf_loader = PyPDFLoader(pdf_path)
loaded_pdf = pdf_loader.load()

# Split the text
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
split_documents = text_splitter.split_documents(loaded_pdf)

# Initialize the vector database with proper embeddings model
persist_directory = "/Users/krishivpatel/Documents/GitHub/ai_agents/RAG_agent_proj"

try:
    vector_store = Chroma.from_documents(
        documents=split_documents,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name="stock_market_performance"
    )

    print(f"Created Chroma Vector Store!")

except Exception as e:
    print(f"There was an error saving documents to the Chroma Vector Store. \n {str(e)}")
    raise


# Now we create our retrieve which is just a way for us to retrieve documents in a predefined manner instead of manually calling similarity_search() method everytime
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}    # K is the number of chunks to return per search of the DB
)

@tool
def retriever_tool(query: str) -> str:
    """ This tool searches and return information from the Stock Market Performance 2024 Document. """

    # Retrieve 5 max relevant docs from vector DB
    docs = retriever.invoke(query)

    if not docs:
        return "I found no relevant documents in the Stock Market Performance 2024 Document that relate to the query."
    
    results = []

    for i, doc in enumerate(docs):
        results.append(f"Document {i}: {doc.page_content}")

    return "\n\n".join(results)


tools = [retriever_tool]

model = model.bind_tools(tools=tools)

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]



