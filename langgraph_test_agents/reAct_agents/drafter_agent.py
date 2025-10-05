from typing import Annotated, TypedDict, Sequence
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()

# This will be the final document
document_content = ""


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


# Initialize our tools
@tool
def update_document(content: str) -> str:
    """ Updates the Document with the provided content. Note that it doesn't append to the document, it overwrites the current one. 
    
    Args:
        content: str
    """

    global document_content
    document_content = content

    # Return success msg back to the llm
    return f"Document has been successfully updated! The contents of the document are provided here: \n {document_content}"


@tool
def save_document(filename: str) -> str:
    """ Saves the document to the provided filename. Filename should be a txt filename.
    
    Args:
        filename: str 
    """
    if not filename.endswith(".txt"):
        filename = f"{filename}.txt"

    try:
        # Save the file
        with open(filename, "w") as f:
            f.write(document_content)

        # Log msg to console
        print(f"\n💾 Document has been saved to: {filename}")

        # Return success msg back to LLM
        return f"Document has been saved successfully to '{filename}'."
    
    except Exception as e:
        print(f"There was an error saving the file. \n {str(e)}")
    

tools = [update_document, save_document]

model = ChatOpenAI(model="gpt-4o").bind_tools(tools)


# Create agent method
def agent(state: AgentState) -> AgentState:

    system_prompt = SystemMessage(content=f"""
    You are Drafter, a helpful writing assistant. You are going to help the user update and modify documents.
    
    - If the user wants to update or modify content, use the 'update' tool with the complete updated content.
    - If the user wants to save and finish, you need to use the 'save' tool.
    - Make sure to always show the current document state after modifications.
    
    The current document content is:{document_content}
    """)
    
    if not state['messages']:
        user_input = "I am going to need your help drafting this document."
        user_msg = HumanMessage(content=user_input)
    else:
        user_input = input("What would you like to do with the document? ")
        print(f"\n👤 USER: {user_input}")
        user_msg = HumanMessage(content=user_input)

    # Create one list with all messages to pass into llm
    all_messages = [system_prompt] + list(state['messages']) + [user_msg]

    response = model.invoke(all_messages)

    print(f"\n🤖 AI: {response.content}")

    # Just a way to print what tools are being used in a nice way
    if hasattr(response, "tool_calls") and response.tool_calls:
        print(f"🔧 USING TOOLS: {[tc['name'] for tc in response.tool_calls]}")

    # Update messages by appending the most recent user msg and the response from the AI
    return {"messages": list(state['messages']) + [user_msg, response]}


# Conditional method
def should_continue(state: AgentState) -> AgentState:
    
    # if messages is empty then continue
    if not state["messages"]:
        return "continue"
    
    messages = state["messages"]

    for message in reversed(messages):

        if isinstance(message, ToolMessage) and "saved" in message.content.lower() and "document" in message.content.lower():
            return "end"
        
    return "continue"



graph = StateGraph(AgentState)

graph.add_node("agent", agent)
tool_node = ToolNode(tools=tools)
graph.add_node("tools", tool_node)

graph.add_edge(START, "agent")
graph.add_edge("agent", "tools")

graph.add_conditional_edges(
    "tools",
    should_continue,
    {
        "continue": "agent",
        "end": END
    }
)

app = graph.compile()

def print_messages(messages):
    """Function I made to print the messages in a more readable format"""
    if not messages:
        return
    
    for message in messages[-3:]:
        if isinstance(message, ToolMessage):
            print(f"\n🛠️ TOOL RESULT: {message.content}")


def main():

    print("\n ===== DRAFTER =====")

    start_state = {"messages": []}

    for intermediate_state in app.stream(start_state, stream_mode="values"):
        if "messages" in intermediate_state:
            print_messages(intermediate_state["messages"])


if __name__ == "__main__":
    main()