import asyncio
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_tool_calling_agent, AgentExecutor

@tool
def get_demo_info(topic: str):
    """Get demo information about a topic (not real-time)"""
    print(f"[debug] demo info for {topic}")
    return f"This is demo information about {topic}."

async def main():
    # Use LangChain's ChatOllama directly
    model = ChatOllama(model="gpt-oss:20b")
    
    # Create DuckDuckGo search tool
    search = DuckDuckGoSearchRun()
    
    # Define available tools
    tools = [search, get_demo_info]
    
    # Create a prompt template for the agent
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant with access to web search. ALWAYS use the duckduckgo_search tool to find current, real-time information from the web.

Available tools:
- duckduckgo_search: Search the web for current, real-time information (USE THIS FOR ALL REAL-TIME QUERIES)
- get_demo_info: Get demo information (only for non-real-time requests)

IMPORTANT: For weather, news, current events, or any real-time information, you MUST use duckduckgo_search first."""),
        ("user", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])
    
    # Create the agent
    agent = create_tool_calling_agent(model, tools, prompt)
    
    # Create the agent executor with limited iterations
    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools, 
        verbose=True,
        max_iterations=5,  # Limit to 5 iterations/tool calls
        early_stopping_method="force"  # Force stop when limit is reached
    )
    
    # Test the agent with a weather query (limited to 5 iterations)
    result = await agent_executor.ainvoke({"input": "What's the current news in india?"})
    print("\n" + "="*50)
    print("Final Answer:", result["output"])

if __name__ == "__main__":
    asyncio.run(main())