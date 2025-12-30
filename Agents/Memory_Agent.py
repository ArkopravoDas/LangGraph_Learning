import os
from typing import TypedDict, List, Union
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

class AgentState(TypedDict):
    messages: List[Union[HumanMessage, AIMessage]]

llm = ChatOpenAI(model="gpt-4.1-mini")

def process(state: AgentState) -> AgentState:
    """This node will solve the request you input"""
    response = llm.invoke(state["messages"])

    state["messages"].append(AIMessage(content=response.content)) 
    print(f"\nAI: {response.content}")
    print("CURRENT STATE: ", state["messages"])

    return state

graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END) 
agent = graph.compile()


conversation_history = []

user_input = input("Enter: ")
while user_input != "exit":
    conversation_history.append(HumanMessage(content=user_input))
    result = agent.invoke({"messages": conversation_history})
    conversation_history = result["messages"]
    user_input = input("Enter: ")

def append_with_limit(filename: str, new_lines: List[str], max_lines: int = 6):
    try:
        with open(filename, "r") as f:
            lines = f.readlines()
    except FileNotFoundError:
        lines = []

    lines.extend(new_lines)

    # Keep only the last `max_lines`
    lines = lines[-max_lines:]

    with open(filename, "w") as f:
        f.writelines(lines)


# with open("logging.txt", "w") as file:
#     file.write("Your Conversation Log:\n")
    
#     for message in conversation_history:
#         if isinstance(message, HumanMessage):
#             file.write(f"You: {message.content}\n")
#         elif isinstance(message, AIMessage):
#             file.write(f"AI: {message.content}\n\n")
#     file.write("End of Conversation")

# print("Conversation saved to logging.txt")

log_lines = []

for message in conversation_history:
    if isinstance(message, HumanMessage):
        log_lines.append(f"You: {message.content}\n")
    elif isinstance(message, AIMessage):
        log_lines.append(f"AI: {message.content}\n")

append_with_limit("logging.txt", log_lines, max_lines=6)

print("Conversation saved to logging.txt (last 6 lines only)")
