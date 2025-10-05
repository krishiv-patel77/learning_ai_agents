"""
This is going to be an AI agent with memory built into it and it will store conversation history within a txt file. 
To limit the amount of input tokens, the in built memory for any given conversation will be limited to 5 Human Messages after which 
the first message will be deleted from memory to make space for the latest message. 
"""

"""
Steps:
1. Make the LLM graph which is very simple
2. Then have an empty list which has the conversation history and a Human_message counter which starts at 0
3. Then, have a do while loop which asks for user_input, appends to convo_hist and invokes the agent, gets the response, updates convo_hist
and then increases human message counter
4. At end of while loop have an if state which sees if counter is equal to 5 and if it is then pop first 2 elements
5. If the user quits the program, save the convo history to a txt file
"""

from typing import TypedDict, List, Dict, Union
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

from dotenv import load_dotenv
import os
from datetime import datetime

load_dotenv()

# Initialize the model
model = ChatOpenAI(model='gpt-4.1-nano')

class AgentState(TypedDict):
    messages: List[Union[HumanMessage, AIMessage]]


# define LLM node
def process(state: AgentState) -> AgentState:
    
    # Query the AI and get a response back from it
    ai_response = model.invoke(state['messages'])

    # Append the response as a new AI Message obj onto the mesages list
    state['messages'].append(AIMessage(content=ai_response.content))

    # print the ai message to the console
    print(f"\n AI: {ai_response.content} \n")

    return state

# Create the graph
graph = StateGraph(AgentState)

# Add llm node to graph
graph.add_node("process", process)

# Add edges
graph.add_edge(START, "process")
graph.add_edge("process", END)

# Compile the graph
app = graph.compile()

# Conversation history and counter initialization
convo_hist = []
human_msg_count = 0

# To store the past convo responses
removed_convo = []


while True:

    user_input = input("Enter Message ('q' to quit): ")

    # Check to see if user quit
    if user_input == "q":
        print("Saving conversation to txt file...")
        break

    # msg to append
    msg = HumanMessage(content=user_input)

    # append to convo_hist as a human message obj
    convo_hist.append(msg)

    # Update the counter
    human_msg_count += 1

    # Check to see if human msg counter is 5 and if so then remove the first 2 messages of the convo hist
    if human_msg_count == 5:
        removed_convo.append(convo_hist[:2])
        convo_hist = convo_hist[2:]

    # invoke the graph and pass in the convo history as the input
    results = app.invoke({'messages': convo_hist})

    # set convo_hist to the new messages returns
    convo_hist = results['messages']


# Save convo to a txt file
with open("convo.txt", "a") as file:
    convo_date = datetime.now().date()
    convo_time = datetime.now().time()

    header = f"Conversation History | Date: {convo_date.strftime("%Y-%m-%d")} | Time: {convo_time.strftime("%H:%M:%S")} \n \n"
    file.write(header)

    for message in convo_hist:
        if isinstance(message, HumanMessage):
            file.write(f"User: {message.content} \n")
        elif isinstance(message, AIMessage):
            file.write(f"AI: {message.content} \n")

    file.write("----------------------- END OF CONVO ----------------------- \n \n")