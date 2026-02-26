from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict, Annotated
from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
import os
load_dotenv()

from langgraph.graph.message import add_messages

class Chatbot(TypedDict):
    
    messages: Annotated[list[BaseMessage],add_messages]
    
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

def chat_node(state:Chatbot):
    
    message = state['messages']
    response = llm.invoke(message)
    return {'messages': [response]}

checkpoint = InMemorySaver()

graph = StateGraph(Chatbot)

graph.add_node("chat_node", chat_node)

graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)


chatbot = graph.compile(checkpointer=checkpoint)

