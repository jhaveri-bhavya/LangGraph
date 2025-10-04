## ReAct Agent- Reasoning and Acting Agent. 
## See "React agent image" for the graph flowchart and better understanding. ``


#Annotated: provides additional context without affecting the type itself. 
#sequence: automatically handle state updates for sequences by adding new messages to chat history. 
#Sequence helps in avoiding list manipulation to the graph nodes. 
from typing import Annotated, Sequence, TypedDict 
from langchain_core.messages import BaseMessage # The foundational class for all message types in LangGraph
from langchain_core.messages import ToolMessage # Passes data back to LLM after it calls a tool such as the content and the tool_call_id
from langchain_core.messages import SystemMessage # Message for providing instructions to the LLM
from langchain_ollama import ChatOllama #llm downloaded locally
from langchain_core.tools import tool

#Add_messages is a reducer function. Which basically retains the new data with the current state. 
from langgraph.graph.message import add_messages

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode 



class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@tool #--> python decorator 
## Why do we need a tool? That's what is a ReAct Agent. See the React Agent Graph image. 

def add(a: int, b:int): 
    """THis is an addition function that adds two numbers together"""
    return a + b


@tool
def subtract(a: int, b:int): 
    """THis is an addition function that adds two numbers together"""
    return a - b


@tool 
def multiply(a: int, b:int): 
    """THis is an addition function that adds two numbers together"""
    return a * b

tools = [add, subtract, multiply]



model = ChatOllama(model="llama3.2:1b").bind_tools(tools) #--> use bind_tools call to pass in the tools for the agent. 

def model_call(state:AgentState) -> AgentState: 
    system_prompt= SystemMessage(content= 
                                 "You are my AI assistant, please ans my question to the best of your ability")
    
    response = model.invoke([system_prompt] +state["messages"]) #--> adding state messages bascially adds the actual query to the system message. 
    return{"messages":[response]} 


#defining conditional edge --> which is basically the looping part through the tool. 


def should_continue(state:AgentState):
    messages = state["messages"]
    last_message = messages[-1]

    if not last_message.tool_calls:
        return "end"
    else: 
        return "continue"
    
##Lets create/visualize the graph now: 

graph = StateGraph(AgentState)
graph.add_node("our_agent", model_call)

#this is how we define the tool node: 
tool_node=ToolNode(tools=tools)

graph.add_node("tools", tool_node)

graph.set_entry_point("our_agent")

graph.add_conditional_edges(
    "our_agent",
    should_continue, 
    {
        "continue" : "tools",
        "end":END,

    }
)

graph.add_edge("tools", "our_agent")

app = graph.compile()


def print_stream(stream):
    for s in stream:
        message =s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else: 
            message.pretty_print()


inputs = {"messages":[("user", "Add 12 + 12 and then multiply the result by 2. Also tell me a joke please.")]}

print_stream(app.stream(inputs, stream_mode="values"))





