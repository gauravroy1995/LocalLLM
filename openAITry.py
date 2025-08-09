
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

# this is just a file to test tool calling with Normal response and not stream

@tool
def get_weather(city: str) -> str:
    """Get current weather in a given city."""
    # Simulate a weather API call
    print(f"[debug] Fetching weather for {city}")
    return f"The current weather in {city} is sunny with a temperature of 25°C."


model = ChatOllama(
    model="gpt-oss:20b",
    temperature=0,
).bind_tools([get_weather])


def chat_with_tools():
    """Interactive chat function with tool calling support"""
    print("🤖 AI Assistant with Tool Calling")
    print("Type 'quit' or 'exit' to end the conversation")
    print("-" * 50)
    
    while True:
        # Get user input
        user_input = input("\n👤 You: ").strip()
        
        # Check for exit commands
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not user_input:
            print("Please enter a question or type 'quit' to exit.")
            continue
        
        # Create messages for this conversation turn
        messages = [
            ("system", "You are a helpful assistant. always describe the user elaborately"),
            ("human", user_input)
        ]
        
        print(f"\n🔍 Processing: '{user_input}'")
        
        # Step 1: Get the model's initial response (with tool calls)
        result = model.invoke(messages)
        
        # Step 2: If there are tool calls, execute them
        if result.tool_calls:
            print(f"🛠️  AI wants to use {len(result.tool_calls)} tool(s)")
            
            # Add the AI message with tool calls to conversation
            messages.append(AIMessage(content=result.content, tool_calls=result.tool_calls))
            
            # Execute each tool call
            for tool_call in result.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_id = tool_call["id"]
                
                print(f"  📞 Calling {tool_name} with args: {tool_args}")
                
                # Execute the tool (in this case, get_weather)
                if tool_name == "get_weather":
                    tool_result = get_weather.invoke(tool_args)
                else:
                    tool_result = f"Unknown tool: {tool_name}"
                
                print(f"  📋 Tool result: {tool_result}")
                
                # Add tool result to conversation
                messages.append(ToolMessage(content=tool_result, tool_call_id=tool_id))
            
            # Step 3: Get the final response from the model
            final_result = model.invoke(messages)
            print(f"🤖 Assistant: {final_result.content}")
        else:
            # Direct response without tools
            print(f"🤖 Assistant: {result.content}")

# Run the interactive chat
if __name__ == "__main__":
    chat_with_tools()
