## Drafter- Agent (see rough sketch of the graph for more details)
## Purpose of the Agent: 
## Create an AI Agentic System that can speed up drafting documents and emails. 
# --> it should have Human-AI collaboration
# --> Human should be able to provide continuous feedback.
# --> Also AI Agent should stop when Human is happy with the draft. 
# --> The system should be fast and be able to save the drafts.


##Notes / Concepts: 
## Python: try-except| with | if not -else | python decorators
#>> some variants of this project are- use whisper model for text to speech conversion. or may be use your own knowledge base or something. 


## the if statements in the code are making our agent more robust.


#Imports:
from typing import Annotated, TypedDict, Sequence
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
import os


## defining global varialble to store document content

document_content = ""

class AgentState(TypedDict): 
    messages: Annotated[Sequence[BaseMessage], add_messages] 


@tool
def update(content: str) -> str:
    """Updates the document with the provided content"""

    global document_content
    document_content = content

    return f"document has been updates successfully! the current content is :\n{document_content}"

@tool
def save(filename: str) -> str:
    """Saves the document to a text file and finishes the process
    Args:
        filename: Name for the text file.    
    """
    #the llm knows the file name has to end with txt. so if it is not then we have added a if statement that it should add the txt there. 
    if not filename.endswith('.txt'):
        filename = f"{filename}.txt"
    
    try:
        with open(filename, "w") as file: 
            file.write(document_content)
            # print(f"\n Document has been saved to: {filename}")

            # Get the absolute file path
            absolute_path = os.path.abspath(filename)
        
            # Return the absolute path to the user
            return f"Document saved successfully to '{filename}'. The file path is: {absolute_path}."
    
    except Exception as e:
        return f" Error saving document: {str(e)}"
    

tools = [update, save]

model = ChatOllama(model="qwen3:8b").bind_tools(tools) #--> use bind_tools call to pass in the tools for the agent


## the agent in our graph is a node. and what does the agent in our graph do? it will be defined by this graph.  

def our_agent(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content= f"""
    You are Drafter, a helpful writing assistant. You are going to help the user update and modify documents.
    - If the user wants to update or modify content, use the 'update' tool with the complete updated content.
    - **CRITICAL INSTRUCTION: When using the 'update' tool, the 'content' argument must be ONLY the plain text of the document. DO NOT wrap the text in extra quotes, JSON objects, or Python braces {{}} around the content.**
    - If the user wants to save and finish, you need to use the 'save' tool.
    - Make sure to always show the current document state after modifications.
    The current document content is: {document_content} """)

#like when we first initialize our agent, we dont directly want the agent to start editing the graph because at first there wont't be any document given. So we would want the agent to say something like hey pass on the document or something. 
    if not state ["messages"]:  #--> "if not " means if there nothing in the "state messages then..."
        user_input = "I'm ready to help you update the document what would you like to create?"
        user_message = HumanMessage(content=user_input)

    else: 
        user_input =  input("\nWhat would you like to do with the document? ")
        print(f"\n USER:{user_input}")
        user_message = HumanMessage(content=user_input)



    all_messages = [system_prompt] + list(state["messages"]) + [user_message]

    response = model.invoke(all_messages)

    ## the print message below is just for the response to look more better in the terminal. 
    print(f"\nAI: {response.content}")
    if hasattr(response, "tool_calls") and response.tool_calls:
        print(f"USING TOOLS: {[tc['name'] for tc in response.tool_calls]}")

    return {"messages": list(state["messages"]) + [user_message, response]}

## coding the conditional edge now. Conditional edge is nothing but the "dotted line from tools to agent or tools to end"
# So basically conditional edge is determining whether to go back to the agent to make changes or end the cycle. 


def should_continue(state: AgentState) -> AgentState:
    """Determine if we should continue or end the ocnversation"""

    messages = state["messages"] 

    if not messages:
        return "continue"

     # This looks for the most recent tool message....
    for message in reversed(messages):
        # ... and checks if this is a ToolMessage resulting from save
        if (isinstance(message, ToolMessage) and 
            "saved" in message.content.lower() and
            "document" in message.content.lower()):
            return "end" # goes to the end edge which leads to the endpoint
        
    return "continue"


def print_messages(messages):
    """Function I made to print the messages in a more readable format"""
    if not messages:
        return
    
    for message in messages[-3:]:
        if isinstance(message, ToolMessage):
            print(f"\n TOOL RESULT: {message.content}")


#finally compiling the graph
graph = StateGraph(AgentState)
graph.add_node("agent", our_agent)
graph.add_node("tools", ToolNode(tools))
graph.set_entry_point("agent")
graph.add_edge("agent", "tools")

graph.add_conditional_edges(
    "tools",
    should_continue,
    {
        "continue" : "agent",
        "end" : END,
    },
)

app = graph.compile()


## function to invoke and run the program
def run_document_agent():
    print("\n ===== DRAFTER =====")
    
    state = {"messages": []}
    
    for step in app.stream(state, stream_mode="values"):
        if "messages" in step:
            print_messages(step["messages"])
    
    print("\n ===== DRAFTER FINISHED =====")

if __name__ == "__main__":
    run_document_agent()