from typing import Annotated, TypedDict, Sequence
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()


# Create a tool be specifying it is a special tool function using the decorator
@tool
def add(a: int, b: int) -> int:
    """ This is an addition func that adds two nums together. """

    return a + b

@tool
def subtract(a: int, b: int) -> int:
    """ This is a subtraction function which subtracts 2 numbers. First number minus second number. """

    return a - b

@tool
def multiply(a: int, b: int) -> int:
    """" This function multiplies a and b together. """

    return a * b

# make a list of all tools
tools = [add, subtract, multiply]

# Now when you initialize the model, bind the tools to it
model = ChatOpenAI(model='gpt-4o').bind_tools(tools)    # Now the model has access to all tools in the list


class AgentState(TypedDict):
    # So basically our datatype is a sequence of base messages and add_messages provides the metadata 
    messages: Annotated[Sequence[BaseMessage], add_messages]


# This will invoke the LLM call and return the response
def process(state: AgentState) -> AgentState:
    
    system_prompt = SystemMessage(content="You are really good at math. Follow the query sequentially and solve what is given to you.")

    response = model.invoke([system_prompt] + state['messages'])        # Since the system prompt and messages are both Lists of BaseMessage class, we can add them together to form a bigger list

    return {'messages': [response]}   # Due to our add_messages thing above, we can now simply append the response to the end of messages by passing in a dict but we have to adhere to the proper data type so we convert to List first

# This is the tool node
tool_node = ToolNode(tools=tools)

# This is the conditional node for the graph. If we need to call a tool still, then continue otherwise end
def should_continue(state: AgentState) -> AgentState:

    # Access the latest message sent by the LLM
    latest_message = state['messages'][-1]

    # If the llm did not call a tool, then end the loop
    if not latest_message.tool_calls:
        return "end"
    
    # Otherwise keep going
    else:
        return "continue"


graph = StateGraph(AgentState)

# add nodes
graph.add_node("tools", tool_node)
graph.add_node("agent", process)

# Add edges
graph.add_edge(START, "agent")

graph.add_conditional_edges(
    "agent",
    should_continue,
    {
        "end": END,
        "continue": "tools"
    }
)

# Add a way back from tools to agent
graph.add_edge("tools", "agent")

app = graph.compile()

# Function to print the streamed response to the console
def print_stream(stream):
    for s in stream:
        # get latest message in stream
        message = s['messages'][-1]

        # If the message is a tool call, then print it normally
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()   # Otherwise use pretty print


query = HumanMessage(content="""First add 26 and 32. Then subtract 18 from that sum. Then multiply it by 3. Then subtract by 40. Then multiply by 2. Then add 10.""")

inputs = {"messages": [query]}

# This is how you stream responses from the app
print_stream(app.stream(inputs, stream_mode="values"))

