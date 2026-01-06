import asyncio
import json
from datetime import datetime
from mcp.server import Server
from mcp.types import Tool, TextContent, ImageContent, EmbeddedResource, Prompt, PromptMessage
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# Initialize MCP Server
app = Server("simple-mcp-server")

# Tool implementations
@app.tool()
def calculator(operation: str, a: float, b: float) -> str:
    """
    Perform basic mathematical operations.
    
    Args:
        operation: The operation to perform (add, subtract, multiply, divide)
        a: First number
        b: Second number
    
    Returns:
        Result of the operation
    """
    print("\nTOOL CALLED: calculator")
    print(f"   Operation: {operation}, a={a}, b={b}")
    
    operations = {
        "add": lambda x, y: x + y,
        "subtract": lambda x, y: x - y,
        "multiply": lambda x, y: x * y,
        "divide": lambda x, y: x / y if y != 0 else "Error: Division by zero"
    }
    
    if operation not in operations:
        return f"Error: Unknown operation '{operation}'. Use: add, subtract, multiply, divide"
    
    result = operations[operation](a, b)
    return f"Result: {result}"


@app.tool()
def get_current_time(timezone: str = "UTC") -> str:
    """
    Get the current time.
    
    Args:
        timezone: Timezone name (default: UTC)
    
    Returns:
        Current time as a string
    """
    print("\nTOOL CALLED: get_current_time")
    print(f"   Timezone: {timezone}")
    
    current_time = datetime.now()
    return f"Current time ({timezone}): {current_time.strftime('%Y-%m-%d %H:%M:%S')}"


@app.tool()
def text_analyzer(text: str) -> str:
    """
    Analyze text and return statistics.
    
    Args:
        text: The text to analyze
    
    Returns:
        Analysis results including word count, character count, etc.
    """
    print("\nTOOL CALLED: text_analyzer")
    print(f"   Text length: {len(text)} characters")
    
    words = text.split()
    sentences = text.count('.') + text.count('!') + text.count('?')
    
    analysis = {
        "word_count": len(words),
        "character_count": len(text),
        "sentence_count": sentences,
        "average_word_length": sum(len(word) for word in words) / len(words) if words else 0
    }
    
    return json.dumps(analysis, indent=2)


# Prompt templates - These define different "modes" for the assistant
@app.prompt()
def math_helper() -> list[PromptMessage]:
    """A prompt to help with mathematical calculations"""
    return [
        PromptMessage(
            role="user",
            content=TextContent(
                type="text",
                text="""You are a specialized math assistant. Your primary focus is helping with calculations.

- Always use the calculator tool for any mathematical operations
- Explain your steps clearly
- Provide additional math context when helpful
- If asked about non-math topics, politely redirect to math-related help"""
            )
        )
    ]


@app.prompt()
def text_assistant() -> list[PromptMessage]:
    """A prompt to help with text analysis"""
    return [
        PromptMessage(
            role="user",
            content=TextContent(
                type="text",
                text="""You are a text analysis specialist. Your expertise is in analyzing written content.

- Use the text_analyzer tool whenever users want to analyze text
- Provide insights about writing quality, readability, and structure
- Offer suggestions for improvement when relevant
- If asked about non-text topics, gently guide back to text analysis"""
            )
        )
    ]


@app.prompt()
def general_assistant() -> list[PromptMessage]:
    """A general purpose assistant prompt"""
    return [
        PromptMessage(
            role="user",
            content=TextContent(
                type="text",
                text="""You are a versatile general-purpose assistant with access to various tools.

- Use calculator for math operations
- Use get_current_time when users ask about time
- Use text_analyzer when users want text statistics
- Be helpful, friendly, and choose the right tool for each task
- You can handle a wide range of topics"""
            )
        )
    ]


# Azure OpenAI Integration with Prompt Support
class MCPAgent:
    def __init__(self):
        # Initialize Azure OpenAI - USER NEEDS TO FILL THESE VALUES
        self.llm = AzureChatOpenAI(
            azure_endpoint="YOUR_AZURE_ENDPOINT",
            api_key="YOUR_API_KEY",
            api_version="2024-02-01",
            deployment_name="YOUR_DEPLOYMENT_NAME",
            temperature=0.7
        )
        
        # Store available prompts
        self.prompts = {
            "math": math_helper,
            "text": text_assistant,
            "general": general_assistant
        }
        
        # Default active prompt
        self.active_prompt = "general"
        
        # Define available tools for the LLM
        self.tools_description = """
Available Tools:
1. calculator(operation: str, a: float, b: float) - Perform math operations (add, subtract, multiply, divide)
2. get_current_time(timezone: str = "UTC") - Get current time
3. text_analyzer(text: str) - Analyze text and return statistics

When you need to use a tool, respond with a JSON object in this format:
{
    "tool": "tool_name",
    "arguments": {
        "arg1": value1,
        "arg2": value2
    }
}

If no tool is needed, just respond naturally.
"""
    
    def set_prompt(self, prompt_name: str) -> str:
        """Change the active prompt"""
        if prompt_name in self.prompts:
            self.active_prompt = prompt_name
            print(f"\nPROMPT ACTIVATED: {prompt_name}")
            return f"Switched to '{prompt_name}' mode"
        else:
            return f"Unknown prompt: {prompt_name}. Available: {', '.join(self.prompts.keys())}"
    
    def get_active_prompt_message(self) -> str:
        """Get the prompt message for the active prompt"""
        prompt_func = self.prompts[self.active_prompt]
        prompt_messages = prompt_func()
        return prompt_messages[0].content.text
    
    async def process_query(self, user_query: str) -> tuple[str, str]:
        """Process user query and decide if tools are needed"""
        
        prompt_instructions = self.get_active_prompt_message()
        
        system_message = SystemMessage(content=f"""{prompt_instructions}

{self.tools_description}

Analyze the user's query and decide if you need to use any tools.
If you need to use a tool, respond ONLY with the JSON format specified above.
If no tool is needed, respond naturally to help the user.""")
        
        human_message = HumanMessage(content=user_query)
        
        tool_used = None
        
        try:
            response = self.llm.invoke([system_message, human_message])
            response_text = response.content
            
            if response_text.strip().startswith('{'):
                try:
                    tool_call = json.loads(response_text)
                    if 'tool' in tool_call and 'arguments' in tool_call:
                        tool_used = tool_call['tool']
                        tool_result = await self.execute_tool(tool_call)
                        
                        followup = HumanMessage(
                            content=f"The tool returned: {tool_result}. Please provide a natural response to the user."
                        )
                        final_response = self.llm.invoke(
                            [system_message, human_message, followup]
                        )
                        return (final_response.content, tool_used)
                except json.JSONDecodeError:
                    pass
            
            return (response_text, tool_used)
            
        except Exception as e:
            return (f"Error processing query: {str(e)}", tool_used)
    
    async def execute_tool(self, tool_call: dict) -> str:
        """Execute the requested tool"""
        tool_name = tool_call['tool']
        arguments = tool_call['arguments']
        
        try:
            if tool_name == "calculator":
                result = calculator(**arguments)
            elif tool_name == "get_current_time":
                result = get_current_time(**arguments)
            elif tool_name == "text_analyzer":
                result = text_analyzer(**arguments)
            else:
                result = f"Unknown tool: {tool_name}"
            
            return result
        except Exception as e:
            return f"Error executing tool '{tool_name}': {str(e)}"


# Main interactive loop
async def main():
    print("=" * 60)
    print("Simple MCP Server with Azure OpenAI")
    print("=" * 60)
    print("\nAvailable Tools:")
    print("  1. calculator - Perform math operations")
    print("  2. get_current_time - Get current time")
    print("  3. text_analyzer - Analyze text statistics")
    print("\nAvailable Prompts (Modes):")
    print("  math - Specialized math assistant")
    print("  text - Text analysis specialist")
    print("  general - General purpose assistant (default)")
    print("\nCommands:")
    print("  /prompt [name] - Switch prompt mode")
    print("  /help - Show this help")
    print("  quit - Exit")
    print("\n" + "=" * 60)
    
    agent = MCPAgent()
    print(f"\nStarting in '{agent.active_prompt}' mode")
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            if not user_input:
                continue
            
            if user_input.startswith('/'):
                parts = user_input.split()
                command = parts[0].lower()
                
                if command == '/prompt' and len(parts) > 1:
                    result = agent.set_prompt(parts[1])
                    print(f"\n{result}")
                    continue
                elif command == '/help':
                    print("\nCommands:")
                    print("  /prompt [name] - Switch prompt mode (math, text, general)")
                    print("  /help - Show this help")
                    print("  quit - Exit")
                    continue
                else:
                    print("\nUnknown command. Type /help for available commands.")
                    continue
            
            print("\nProcessing...", end='', flush=True)
            response, tool_used = await agent.process_query(user_input)
            print("\r" + " " * 20 + "\r", end='')
            
            if tool_used:
                print(f"\nTool Used: {tool_used}")
            else:
                print("\nTool Used: None (Direct response)")
            
            print(f"\nAssistant: {response}")
            print("\n" + "-" * 60)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {str(e)}")


if __name__ == "__main__":
    print("\nIMPORTANT: Update Azure OpenAI credentials in the code before running!")
    print("  - azure_endpoint")
    print("  - api_key")
    print("  - deployment_name\n")
    
    asyncio.run(main())