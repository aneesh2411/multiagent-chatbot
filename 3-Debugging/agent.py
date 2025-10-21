from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import tools_condition
from langchain_core.tools import tool 
from langchain_core.messages import BaseMessage
from langchain_core import messages
import os
from dotenv import load_dotenv
load_dotenv()

os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
os.environ["LANGSMITH_API_KEY"]=os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_TRACING"]="true"
os.environ["LANGSMITH_PROJECT"]="Test-Project"

from langchain.chat_models import init_chat_model

model = init_chat_model("groq:llama-3.1-8b-instant")

class State(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]

def bind_tool():
    from langchain_core.tools import tool
    from langgraph.checkpoint.memory import MemorySaver
    from traitlets.config import configurable

    memory = MemorySaver()

    @tool
    def add(a:float,b:float) -> int:
        """ this tool is used to add two integers"""
        return a+b

    tools_node = ToolNode([add])

    llm_with_tools = model.bind_functions([add])
    def call_llm_model(state:State):
        messages = [{"role":"system","content":"You are a helpful assistant. only use tools when required"}] + state["messages"]
        return {"messages":[llm_with_tools.invoke(messages)]}

    graph = StateGraph(State)
    graph.add_node("tool_calling_llm",call_llm_model)
    graph.add_node("tools",tools_node)

    graph.add_edge(START,"tool_calling_llm")
    graph.add_conditional_edges("tool_calling_llm",tools_condition)
    graph.add_edge("tools","tool_calling_llm")

    tool_graph = graph.compile()
    return tool_graph

tool_agent = bind_tool()