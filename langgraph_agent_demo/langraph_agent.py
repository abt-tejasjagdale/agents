import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver  # Add this import
from langgraph.graph import END, START, StateGraph, add_messages, message
from langgraph.types import Command
from model import ask_llm_for_answer
from openai import OpenAI
from startup_prompts import (
    chat_agent_prompt,
    report_agent_prompt,
    research_agent_prompt,
)
from state import AgentState

# load all the environment variables
load_dotenv()


# Define the Nodes
# --- CHAT NODE ---
def chat_node(state: AgentState):
    # Prepare messages for LLM
    llm_messages = [
        {"role": "system", "content": chat_agent_prompt},
        *[
            {"role": "user" if m.type == "human" else "assistant", "content": m.content}
            for m in state["messages"]
        ],
    ]

    llm_message = ask_llm_for_answer(llm_messages)
    content = llm_message.content if llm_message.content else ""

    # Determine the next step based on LLM output
    target = "chat"
    if "[RESEARCH]" in content:
        target = "research"
    elif "[READY]" in content:
        target = "report"

    # Clean the tags out of the response for the user
    clean_content = content.replace("[RESEARCH]", "").replace("[READY]", "").strip()

    return {"messages": [AIMessage(content=clean_content)], "next_step": target}


# --- RESEARCH NODE ---
def research_node(state: AgentState):
    print("--- 🔍 RESEARCH NODE TRIGGERED ---")

    # We use research_agent_prompt here
    llm_messages = [
        {"role": "system", "content": research_agent_prompt},
        *[
            {"role": "user" if m.type == "human" else "assistant", "content": m.content}
            for m in state["messages"]
        ],
    ]

    research_result = ask_llm_for_answer(
        llm_messages, file_search=True, web_search=True
    )

    return {
        "messages": [
            AIMessage(
                content="I have gathered the research data. What would you like to do next?"
            )
        ],
        "research_data": research_result.content,
        "next_step": "chat",  # Go back to chat
    }


# --- REPORT NODE ---
def generate_report_node(state: AgentState):
    print("--- 📄 GENERATE REPORT NODE TRIGGERED ---")

    # Pass the user's original idea + the research findings to the report agent
    input_data = (
        f"Research Data: {state.get('research_data')}\nHistory: {state['messages']}"
    )

    llm_messages = [
        {"role": "system", "content": report_agent_prompt},
        {
            "role": "user",
            "content": f"Generate the JSON report for this data: {input_data}",
        },
    ]

    report_result = ask_llm_for_answer(llm_messages)

    return {
        "report": report_result.content,
        "messages": [
            AIMessage(
                content="✅ Your validation report is ready! You can view it in the sidebar."
            )
        ],
        "next_step": "chat",  # Reset to chat so user can ask questions about the report
    }


def router(state: AgentState):
    # This function decides where to go next based on the 'next_step' flag
    if state["next_step"] == "research":
        return "research_node"
    elif state["next_step"] == "report":
        return "generate_report_node"
    else:
        return END


# 1. ADD A CHECKPOINTER
memory = MemorySaver()

workflow = StateGraph(AgentState)

workflow.add_node("chat_node", chat_node)
workflow.add_node("research_node", research_node)
workflow.add_node("generate_report_node", generate_report_node)

workflow.add_edge(START, "chat_node")

workflow.add_conditional_edges(
    "chat_node",
    router,
    {
        "research_node": "research_node",
        "generate_report_node": "generate_report_node",
        "__end__": END,
    },
)

workflow.add_edge("research_node", "chat_node")
workflow.add_edge("generate_report_node", "chat_node")

# 2. COMPILE WITH CHECKPOINTER
app = workflow.compile(checkpointer=memory)

# 3. CORRECT INTERACTIVE LOOP
if __name__ == "__main__":
    # We use a thread_id to identify this specific conversation
    config = {"configurable": {"thread_id": "1"}}

    print("Interactive Agent Started")
    print("Type 'exit' to quit\n")

    while True:
        user_input = input("\nUser: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break

        # IMPORTANT: We only send the NEW message.
        # The checkpointer (memory) automatically loads the previous research_data and history.
        input_data = {"messages": [HumanMessage(content=user_input)]}

        # Invoke the app with the config
        output = app.invoke(input_data, config=config)

        # Print the last message from the assistant
        # (The graph might have run: chat -> research -> chat, so we want the final response)
        print("Assistant:", output["messages"][-1].content)

        # Check for the report (Artifact)
        if output.get("report"):
            print("\n--- [ARTIFACT: JSON REPORT] ---")
            # Just show a snippet of the JSON
            print(output["report"][:300] + "...")
