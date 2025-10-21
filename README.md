# LangGraph Multi-Agent System: Complete Learning Guide

This repository contains a comprehensive implementation of a supervised multi-agent system using LangGraph, along with detailed explanations of key concepts learned during development.

## 🎯 Project Overview

This project demonstrates how to build an intelligent multi-agent system where a **supervisor agent** coordinates specialized agents (researcher, analyst, writer) to complete complex tasks. The system showcases advanced LangGraph concepts including state management, conditional routing, and agent coordination.

## 🏗️ Architecture

### System Components

1. **Supervisor Agent** - The "brain" that coordinates workflow
2. **Researcher Agent** - Gathers information and data
3. **Analyst Agent** - Analyzes data and provides insights
4. **Writer Agent** - Creates professional reports and summaries

### Workflow Flow

```
User Request → Supervisor → Researcher → Supervisor → Analyst → Supervisor → Writer → Supervisor → END
```

## 📚 Key Learnings

### 1. State Management in LangGraph

#### MessagesState vs Custom State
```python
# Inherit from MessagesState for automatic message handling
class SupervisorState(MessagesState):
    next_agent: str = ""
    research_data: str = ""
    analysis: str = ""
    final_report: str = ""
    task_complete: bool = False
    current_task: str = ""
```

**Key Insights:**
- `MessagesState` automatically handles conversation history
- Custom fields extend the base functionality
- State is always a dictionary structure
- Agents read from state and return updates (don't modify directly)

#### State Update Pattern
```python
def agent_function(state: SupervisorState) -> Dict:
    # READ from state
    task = state.get("current_task", "")
    
    # PROCESS work
    
    # RETURN updates
    return {
        "messages": [AIMessage(content="Work complete")],
        "research_data": "Findings...",
        "next_agent": "supervisor"
    }
```

### 2. Message Types and Usage

#### Core Message Types
```python
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

# HumanMessage - User input
HumanMessage(content="Research AI in business")

# AIMessage - Agent responses
AIMessage(content="I'll research that topic")

# SystemMessage - Instructions/prompts
SystemMessage(content="You are a research assistant")

# ToolMessage - Tool outputs (usually automatic)
ToolMessage(content="Search results...", tool_call_id="search_123")
```

#### When to Use Each Type
- **HumanMessage**: User input and requests
- **AIMessage**: Agent responses and outputs
- **SystemMessage**: System instructions and prompts
- **ToolMessage**: Tool execution results

### 3. Template-Based Prompting

#### ChatPromptTemplate Usage
```python
from langchain_core.prompts import ChatPromptTemplate

def create_supervisor_chain():
    supervisor_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a supervisor managing a team of agents:
        
1. Researcher - Gathers information and data
2. Analyst - Analyzes data and provides insights  
3. Writer - Creates reports and summaries

Based on the current state and conversation, decide which agent should work next.
If the task is complete, respond with 'DONE'.

Current state:
- Has research data: {has_research}
- Has analysis: {has_analysis}
- Has report: {has_report}

Respond with ONLY the agent name (researcher/analyst/writer) or 'DONE'.
"""),
        ("human", "{task}")
    ])
    
    return supervisor_prompt | llm
```

**Benefits:**
- Dynamic content insertion
- Reusable prompt templates
- Cleaner than hardcoded strings
- Better maintainability

### 4. Conditional Routing

#### Router Function
```python
def router(state: SupervisorState) -> Literal["supervisor", "researcher", "analyst", "writer", "__end__"]:
    """Routes to next agent based on state"""
    
    next_agent = state.get("next_agent", "supervisor")
    
    if next_agent == "end" or state.get("task_complete", False):
        return END
        
    if next_agent in ["supervisor", "researcher", "analyst", "writer"]:
        return next_agent
        
    return "supervisor"
```

#### Conditional Edges Setup
```python
workflow.add_conditional_edges(
    node,           # FROM which node
    router,         # WHICH function decides where to go
    {               # MAPPING of decisions to destinations
        "supervisor": "supervisor",
        "researcher": "researcher",
        "analyst": "analyst",
        "writer": "writer",
        END: END
    }
)
```

**Key Concepts:**
- Dynamic routing based on state
- Each agent can route to any other agent
- Supervisor controls the workflow progression
- Flexible and intelligent workflow management

### 5. Agent Design Patterns

#### Supervisor Agent Pattern
```python
def supervisor_agent(state: SupervisorState) -> Dict:
    # 1. Inspect current state
    has_research = bool(state.get("research_data", ""))
    has_analysis = bool(state.get("analysis", ""))
    has_report = bool(state.get("final_report", ""))
    
    # 2. Get AI decision
    chain = create_supervisor_chain()
    decision = chain.invoke({
        "task": task,
        "has_research": has_research,
        "has_analysis": has_analysis,
        "has_report": has_report
    })
    
    # 3. Parse and route
    decision_text = decision.content.strip().lower()
    if "done" in decision_text or has_report:
        next_agent = "end"
    elif "researcher" in decision_text or not has_research:
        next_agent = "researcher"
    # ... more conditions
    
    # 4. Return updates
    return {
        "messages": [AIMessage(content=supervisor_msg)],
        "next_agent": next_agent,
        "current_task": task
    }
```

#### Specialized Agent Pattern
```python
def researcher_agent(state: SupervisorState) -> Dict:
    # 1. Get context
    task = state.get("current_task", "research topic")
    
    # 2. Create specialized prompt
    research_prompt = f"""As a research specialist, provide comprehensive information about: {task}

    Include:
    1. Key facts and background
    2. Current trends or developments
    3. Important statistics or data points
    4. Notable examples or case studies
    
    Be concise but thorough."""
    
    # 3. Get LLM response
    research_response = llm.invoke([HumanMessage(content=research_prompt)])
    research_data = research_response.content
    
    # 4. Return updates
    return {
        "messages": [AIMessage(content=agent_message)],
        "research_data": research_data,
        "next_agent": "supervisor"
    }
```

### 6. Workflow Construction

#### Graph Building Process
```python
# 1. Create workflow with custom state
workflow = StateGraph(SupervisorState)

# 2. Add agent nodes
workflow.add_node("supervisor", supervisor_agent)
workflow.add_node("researcher", researcher_agent)
workflow.add_node("analyst", analyst_agent)
workflow.add_node("writer", writer_agent)

# 3. Set entry point
workflow.set_entry_point("supervisor")

# 4. Add conditional routing for all nodes
for node in ["supervisor", "researcher", "analyst", "writer"]:
    workflow.add_conditional_edges(
        node,
        router,
        {
            "supervisor": "supervisor",
            "researcher": "researcher",
            "analyst": "analyst",
            "writer": "writer",
            END: END
        }
    )

# 5. Compile the workflow
graph = workflow.compile()
```

### 7. Invocation and Usage

#### Proper Invocation Pattern
```python
# Correct way to invoke
response = graph.invoke({
    "messages": [HumanMessage(content="Research AI in business")]
})

# Access results
final_report = response["final_report"]
research_data = response["research_data"]
analysis = response["analysis"]
conversation_history = response["messages"]
```

#### State Structure After Invocation
```python
response = {
    "messages": [
        HumanMessage(content="Research AI in business"),
        AIMessage(content="📋 Supervisor: Let's start with research..."),
        AIMessage(content="🔍 Researcher: I've completed the research..."),
        AIMessage(content="📋 Supervisor: Research done. Time for analysis..."),
        AIMessage(content="📊 Analyst: I've completed the analysis..."),
        AIMessage(content="📋 Supervisor: Analysis complete. Let's create the report..."),
        AIMessage(content="✍️ Writer: Report complete! See below for the full document.")
    ],
    "research_data": "AI is transforming business through automation...",
    "analysis": "Key insights: 1. Cost reduction 2. Efficiency gains...",
    "final_report": "📄 FINAL REPORT\n==================\n...",
    "task_complete": True,
    "current_task": "Research AI in business"
}
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Groq API key
- Required packages (see requirements.txt)

### Installation
```bash
pip install -r requirements.txt
```

### Environment Setup
```bash
# Create .env file
echo "GROQ_API_KEY=your_groq_api_key_here" > .env
```

### Running the System
```python
# Import and run
from multiagent import graph

# Invoke with a task
response = graph.invoke({
    "messages": [HumanMessage(content="Research AI in business")]
})

# Get the final report
print(response["final_report"])
```

## 📁 Project Structure

```
multiagent-chatbot/
├── 1-BasicChatbot/           # Basic chatbot implementation
├── 3-Debugging/              # Debugging tools and techniques
├── 4-workflow/               # Workflow examples
├── 5-multiagent/             # Multi-agent system implementation
├── main.py                   # Main application entry point
├── requirements.txt          # Python dependencies
├── pyproject.toml           # Project configuration
└── README.md                 # This file
```

## 🎓 Key Takeaways

### 1. **State Management is Critical**
- Use `MessagesState` for conversation handling
- Extend with custom fields for workflow tracking
- Always return updates, never modify state directly

### 2. **Message Types Matter**
- Use appropriate message types for different purposes
- `HumanMessage` for user input
- `AIMessage` for agent responses
- `SystemMessage` for instructions

### 3. **Template-Based Prompting**
- Use `ChatPromptTemplate` for dynamic prompts
- Better than hardcoded strings
- Enables reusable prompt patterns

### 4. **Conditional Routing Enables Flexibility**
- Supervisor can make intelligent routing decisions
- Each agent can route to any other agent
- Workflow adapts based on current state

### 5. **Agent Specialization**
- Each agent has a specific role and expertise
- Clear separation of concerns
- Easier to maintain and extend

### 6. **Proper Invocation**
- Always provide proper state structure
- Use `HumanMessage` for user input
- Access results from returned state

## 🔧 Advanced Concepts

### Error Handling
```python
def robust_agent(state: SupervisorState) -> Dict:
    try:
        # Agent logic
        result = process_task(state)
        return {"messages": [AIMessage(content=result)]}
    except Exception as e:
        return {
            "messages": [AIMessage(content=f"Error: {str(e)}")],
            "next_agent": "supervisor"
        }
```

### State Validation
```python
def validate_state(state: SupervisorState) -> bool:
    required_fields = ["messages", "current_task"]
    return all(field in state for field in required_fields)
```

### Custom Tool Integration
```python
@tool
def custom_search(query: str) -> str:
    """Custom search tool"""
    # Implementation
    return search_results

# Use in agent
agent_llm = llm.bind_tools([custom_search])
```

## 📖 Further Reading

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [LangChain Core Messages](https://python.langchain.com/docs/modules/model_io/messages/)
- [Multi-Agent Systems Best Practices](https://docs.langchain.com/docs/use-cases/multi-agent)

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve this learning resource.

## 📄 License

This project is open source and available under the MIT License.

---

**Happy Learning! 🚀**

This repository represents a comprehensive journey through LangGraph multi-agent systems, from basic concepts to advanced implementation patterns. Each section builds upon the previous, creating a solid foundation for building intelligent, coordinated AI systems.
