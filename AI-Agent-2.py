## Building a chatbot with memory
# the disadvantage of this bot is it stores your prevous messages. Meaning for everyinput the messages that are stored in the database goes on increasing. This means more storage required and more tokens leading to cost. 
# A way to mitigate this disadvantage would be to eliminate earliest or 2 messages as the conversation gets bigger and bigger. 

import os 
from typing import TypedDict, List, Union
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage


class AgentState(TypedDict):
    ## HumanMessage and AI Message are datatypes in Langgraph. 
    ## So defining HumanMessages or AI Message allows us to store whether the chat message was Human or AI. It will be helpful for us in the chatbot.
    messages: List[Union[HumanMessage,AIMessage]] ##using Union function. --> Helps define both datatypes. 

llm = ChatOllama(model="llama3.2:1b")

def process(state:AgentState) -> AgentState:
    """This node will solve the request you input"""
    response = llm.invoke(state["messages"])

    state["messages"].append(AIMessage(content=response.content))
    print(f"\nAI:{response.content}")
    print ("Current state: ", state["messages"])

    return state

graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START,"process")
graph.add_edge("process", END)
agent= graph.compile()

conversation_history=[]

user_input=input("Enter: ")
while user_input != "exit":
    conversation_history.append(HumanMessage(content=user_input))

    # invoking the agent. What is the agent? tje compiled version of the graph which we defined above i.e agent=statecompile(). 
    #Also we are invoking
    result = agent.invoke({"messages": conversation_history}) 
    conversation_history=result["messages"]
    user_input= input("Enter: ")

## Now lets create a text file where we can store our responses. Ideally we can store the responses in a vector database. 

with open("logging.txt", "w") as file: 
    file.write("Your conversation Log:\n")
    for message in conversation_history:
        if isinstance(message, HumanMessage):
            file.write(f"You:{message.content}\n")
        elif isinstance(message, AIMessage):
            file.write(f"AI: {message.content}\n\n")
    file.write("End of Conversation")

print("conversation saved to logging.txt")