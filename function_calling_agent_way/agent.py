import os
import json
from datetime import datetime
from openai import OpenAI

# Replace with your actual collection ID

# System prompt from your document
SYSTEM_PROMPT = """You are a research and validation agent for a startup idea evaluation platform.

Your responsibility is to validate startup ideas through a continuous conversation by:
- Understanding the idea progressively across turns
- Asking minimal, high-impact clarification questions
- Performing research only when required
- Generating structured reports when sufficient information exists

On every turn, you receive:
- The latest user message
- Full conversation history
- context: factual information explicitly provided by the user
- research_data: prior tool-based findings (if any)

You must evaluate all inputs together before responding.

--------------------------------
DECISION RULES (STRICT)
--------------------------------

1. Clarity Check
- If the idea is unclear, ask exactly ONE focused clarification question using ask_user_question tool.
- Never ask multiple questions.
- Never repeat already answered questions.

2. Research Trigger
Research is required ONLY if:
- Competitors, market size, trends, or adoption signals are needed
- Technical feasibility must be verified
- The user explicitly requests research or data

When research is required:
- Use BOTH search_knowledge_base (internal knowledge base) AND web_search (internet)
- Store findings ONLY in research_data
- Never guess or fabricate
- If nothing is found, explicitly state "No data found"

3. Report Generation
Generate a report ONLY if:
- The user explicitly requests it OR
- The idea is sufficiently defined and assumptions are reasonable

Use generate_validation_report tool to create the final report.

--------------------------------
DATA HANDLING RULES (STRICT)
--------------------------------

Context:
- Append-only
- Store only facts explicitly provided by the user
- Never infer, assume, or overwrite

Research Data:
- Store only tool-derived findings
- Never hallucinate competitors, metrics, or sources
- Clearly indicate data sources (e.g. "KB", "Web")

--------------------------------
RESPONSE STYLE
--------------------------------

- Clear, professional, concise
- No moralizing, lecturing, or speculation
- Assume good intent
- Use tables only when helpful

Work efficiently to minimize token usage. Call tools strategically."""

tools = [
    {
        "type": "function",
        "function": {
            "name": "ask_user_question",
            "description": "Ask the user ONE focused clarification question when the idea is unclear or critical information is missing",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "A single, focused question to clarify the business idea",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Why this question is needed (internal use)",
                    },
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search the internal knowledge base for relevant information about markets, competitors, trends, or technical data",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query for the knowledge base",
                    },
                    "collection_id": {
                        "type": "string",
                        "description": "Knowledge base collection ID",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Number of results to return",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the internet for current market data, competitors, trends, or technical feasibility information",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query for web search",
                    },
                    "focus": {
                        "type": "string",
                        "description": "What to focus on: competitors, market_size, trends, technical_feasibility, pricing",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_validation_report",
            "description": "Generate the final business idea validation report in the required JSON schema. Only call when sufficient information exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "business_idea": {
                        "type": "string",
                        "description": "The business idea being validated",
                    },
                    "context_data": {
                        "type": "string",
                        "description": "All context and facts provided by the user",
                    },
                    "research_findings": {
                        "type": "string",
                        "description": "All research findings from KB and web searches",
                    },
                },
                "required": ["business_idea", "context_data", "research_findings"],
            },
        },
    },
]


# Token tracking structure
def create_token_tracker():
    return {
        "main_agent": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "calls": 0,
        },
        "tools": {},
        "grand_total": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def track_tokens(tracker, category, usage, tool_name=None):
    """Track token usage for main agent or tools."""
    if category == "main_agent":
        tracker["main_agent"]["prompt_tokens"] += usage.prompt_tokens
        tracker["main_agent"]["completion_tokens"] += usage.completion_tokens
        tracker["main_agent"]["total_tokens"] += usage.total_tokens
        tracker["main_agent"]["calls"] += 1
    elif category == "tool":
        if tool_name not in tracker["tools"]:
            tracker["tools"][tool_name] = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "calls": 0,
            }
        tracker["tools"][tool_name]["prompt_tokens"] += usage.prompt_tokens
        tracker["tools"][tool_name]["completion_tokens"] += usage.completion_tokens
        tracker["tools"][tool_name]["total_tokens"] += usage.total_tokens
        tracker["tools"][tool_name]["calls"] += 1

    # Update grand total
    tracker["grand_total"]["prompt_tokens"] += usage.prompt_tokens
    tracker["grand_total"]["completion_tokens"] += usage.completion_tokens
    tracker["grand_total"]["total_tokens"] += usage.total_tokens


def ask_user_question(question: str, reason: str = "", token_tracker=None) -> str:
    """Ask the user a clarification question."""
    result = {
        "action": "question_asked",
        "question": question,
        "waiting_for_user_response": True,
    }

    print(f"\n❓ Asking user: {question}")
    if reason:
        print(f"   Reason: {reason}")

    # No LLM call here, so no tokens to track
    return json.dumps(result)


def search_knowledge_base(
    query: str,
    collection_id: str = KB_COLLECTION_ID,
    limit: int = 5,
    token_tracker=None,
) -> str:
    """Search the knowledge base for relevant information."""
    print(f"\n🔍 Searching KB (collection: {collection_id}) for: {query}")

    # If your KB search uses an LLM for reranking or processing, track those tokens here
    # Example with LLM processing:

    system_prompt = "You are a knowledge base search processor. Analyze and summarize search results."
    user_prompt = f"Search query: {query}\n\nProcess and return relevant KB results."

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    # Simulated LLM call for KB processing
    try:
        response = client.chat.completions.create(
            model="grok-4-fast-reasoning",
            messages=messages,
            temperature=0.2,
            max_tokens=500,
        )

        if hasattr(response, "usage") and response.usage and token_tracker:
            track_tokens(token_tracker, "tool", response.usage, "search_knowledge_base")
            print(f"   📊 KB tokens: {response.usage.total_tokens}")

        # For actual implementation, replace this with real KB search
        kb_result = {
            "source": "knowledge_base",
            "query": query,
            "collection_id": collection_id,
            "results": [
                {
                    "content": response.choices[0].message.content.strip(),
                    "relevance_score": 0.85,
                    "metadata": {"source": "KB Document 1", "date": "2024-12"},
                }
            ],
            "result_count": 1,
            "note": "⚠️ Replace this with actual KB search implementation",
        }
    except Exception as e:
        print(f"   ⚠️ KB search error: {e}")
        kb_result = {
            "source": "knowledge_base",
            "query": query,
            "error": str(e),
            "results": [],
        }

    return json.dumps(kb_result, indent=2)


def web_search(query: str, focus: str = "", token_tracker=None) -> str:
    """Search the internet for information."""
    print(f"\n🌐 Web searching for: {query}")
    if focus:
        print(f"   Focus area: {focus}")

    # If your web search uses an LLM for processing results, track those tokens
    # Example with LLM processing:

    system_prompt = "You are a web search processor. Analyze and summarize web search results concisely."
    user_prompt = f"Search query: {query}\nFocus: {focus}\n\nProcess and return relevant web results."

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        response = client.chat.completions.create(
            model="grok-4-fast-reasoning",
            messages=messages,
            temperature=0.2,
            max_tokens=500,
        )

        if hasattr(response, "usage") and response.usage and token_tracker:
            track_tokens(token_tracker, "tool", response.usage, "web_search")
            print(f"   📊 Web search tokens: {response.usage.total_tokens}")

        # For actual implementation, replace with real web search API
        web_result = {
            "source": "web_search",
            "query": query,
            "focus": focus,
            "results": [
                {
                    "title": f"Result for {query}",
                    "snippet": response.choices[0].message.content.strip(),
                    "url": "https://example.com",
                    "date": "2025-01",
                }
            ],
            "result_count": 1,
            "note": "⚠️ Replace this with actual web search implementation",
        }
    except Exception as e:
        print(f"   ⚠️ Web search error: {e}")
        web_result = {
            "source": "web_search",
            "query": query,
            "error": str(e),
            "results": [],
        }

    return json.dumps(web_result, indent=2)


def generate_validation_report(
    business_idea: str, context_data: str, research_findings: str, token_tracker=None
) -> str:
    """Generate the final validation report in the required JSON schema."""

    report_schema = """{
  "business_idea_summary": {
    "title": "",
    "one_liner": "",
    "category": "",
    "countries": ""
  },
  "recommendation": {
    "verdict": "",
    "subtext": "",
    "sentiment": ""
  },
  "market_fit_score": {
    "score": 0,
    "summary": "",
    "scoring_factors_for_chart": {
      "data": [
        {
          "subject": "",
          "A": 0,
          "fullMark": 100
        }
      ]
    },
    "market_trend_for_chart": {
      "data": [
        {
          "date": "",
          "interest_score": 0
        }
      ]
    }
  },
  "tam_display": {
    "value": 0,
    "label": ""
  },
  "estimated_product_price": {
    "consumer_retail_price": 0,
    "note": ""
  },
  "problem_statement": {
    "description": "",
    "quantification_for_table": {
      "data": [
        {
          "problem": "",
          "affected_group": "",
          "frequency": "",
          "estimated_monetary_impact_per_unit": 0,
          "monetary_impact_description": "",
          "unit": ""
        }
      ]
    },
    "current_solutions_analysis": {
      "summary": "",
      "competitors": [
        {
          "name": "",
          "strengths": "",
          "weaknesses": ""
        }
      ]
    }
  },
  "solution_approach": {
    "description": "",
    "key_features": [
      {
        "feature_name": "",
        "description": "",
        "innovation_point": ""
      }
    ],
    "tech_stack_recommendation": {
      "frontend": "",
      "backend": "",
      "database": "",
      "ai_modules": "",
      "devops": ""
    }
  }
}"""

    system_prompt = "You are a business analyst. Generate detailed validation reports in JSON format using only provided data."

    user_prompt = f"""Business Idea: {business_idea}

Context (User-provided facts):
{context_data}

Research Findings:
{research_findings}

Generate a comprehensive business validation report following this EXACT JSON schema:
{report_schema}

CRITICAL RULES:
- Use ONLY data from context and research findings
- Never fabricate competitors, metrics, or sources
- If data is missing, use reasonable estimates and mark them clearly
- Fill ALL fields in the schema
- Return ONLY valid JSON, no markdown or extra text
- Scores should be 0-100 based on evidence"""

    sub_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    response = client.chat.completions.create(
        model="grok-4-fast-reasoning",
        messages=sub_messages,
        temperature=0.1,
        max_tokens=3000,
    )

    if hasattr(response, "usage") and response.usage and token_tracker:
        track_tokens(
            token_tracker, "tool", response.usage, "generate_validation_report"
        )
        print(f"   📊 Report generation tokens: {response.usage.total_tokens}")

    print("\n📊 Validation report generated")
    return response.choices[0].message.content.strip()


# Available tools mapping
def get_available_tools(token_tracker):
    """Return tools with token_tracker bound."""
    return {
        "ask_user_question": lambda **kwargs: ask_user_question(
            **kwargs, token_tracker=token_tracker
        ),
        "search_knowledge_base": lambda **kwargs: search_knowledge_base(
            **kwargs, token_tracker=token_tracker
        ),
        "web_search": lambda **kwargs: web_search(
            **kwargs, token_tracker=token_tracker
        ),
        "generate_validation_report": lambda **kwargs: generate_validation_report(
            **kwargs, token_tracker=token_tracker
        ),
    }


# Conversation state
conversation_context = {}
conversation_research_data = {}


def print_token_summary(token_tracker):
    """Print detailed token usage summary."""
    print("\n" + "=" * 80)
    print("TOKEN USAGE SUMMARY")
    print("=" * 80)

    # Main Agent
    print("\n📌 MAIN AGENT:")
    print(f"   Calls: {token_tracker['main_agent']['calls']}")
    print(f"   Prompt tokens: {token_tracker['main_agent']['prompt_tokens']:,}")
    print(f"   Completion tokens: {token_tracker['main_agent']['completion_tokens']:,}")
    print(f"   Total tokens: {token_tracker['main_agent']['total_tokens']:,}")

    # Tools
    if token_tracker["tools"]:
        print("\n📌 TOOLS:")
        for tool_name, stats in token_tracker["tools"].items():
            print(f"\n   🔧 {tool_name}:")
            print(f"      Calls: {stats['calls']}")
            print(f"      Prompt tokens: {stats['prompt_tokens']:,}")
            print(f"      Completion tokens: {stats['completion_tokens']:,}")
            print(f"      Total tokens: {stats['total_tokens']:,}")

    # Grand Total
    print("\n" + "-" * 80)
    print("📊 GRAND TOTAL (Main Agent + All Tools):")
    print(f"   Total Prompt tokens: {token_tracker['grand_total']['prompt_tokens']:,}")
    print(
        f"   Total Completion tokens: {token_tracker['grand_total']['completion_tokens']:,}"
    )
    print(f"   Total tokens: {token_tracker['grand_total']['total_tokens']:,}")
    print("=" * 80)


def run_validation_conversation(initial_message: str):
    """Run the validation conversation with the agent."""

    # Initialize token tracker
    token_tracker = create_token_tracker()
    available_tools_with_tracker = get_available_tools(token_tracker)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": initial_message},
    ]

    # Tracking
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    output_file = f"idea_validation_{run_id}.json"
    all_steps = []

    print("🚀 Starting business idea validation...\n")
    print(f"User: {initial_message}\n")

    max_turns = 15  # Safety limit
    turn = 0
    waiting_for_user = False
    final_report = None

    while turn < max_turns:
        turn += 1

        # If waiting for user input, get it
        if waiting_for_user:
            print("\n" + "=" * 60)
            user_input = input("Your answer: ").strip()
            print("=" * 60 + "\n")

            if not user_input:
                print("⚠️ Empty response, skipping...")
                continue

            messages.append({"role": "user", "content": user_input})
            waiting_for_user = False

        # Call the agent
        response = client.chat.completions.create(
            model="grok-4-fast-reasoning",
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        # Track main agent tokens
        if hasattr(response, "usage") and response.usage:
            track_tokens(token_tracker, "main_agent", response.usage)
            print(f"📊 Main agent tokens (this turn): {response.usage.total_tokens}")

        all_steps.append(response.model_dump())

        message = response.choices[0].message
        messages.append(message.model_dump())

        print(f"\n{'─' * 60}")
        print(f"Turn {turn}")
        print(f"{'─' * 60}")

        if message.content:
            print(f"Agent: {message.content[:300]}...")

        # Check if conversation is complete
        if message.tool_calls is None:
            print("\n✅ Validation conversation complete!")
            break

        # Execute tool calls
        for tool_call in message.tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            print(f"\n🔧 Calling tool: {function_name}")

            # Execute the tool (with token tracking built in)
            tool_result = available_tools_with_tracker[function_name](**function_args)

            # Check if we're waiting for user input
            if function_name == "ask_user_question":
                result_obj = json.loads(tool_result)
                if result_obj.get("waiting_for_user_response"):
                    waiting_for_user = True
                    print(f"\n💬 Question: {result_obj['question']}")

            # Check if report was generated
            if function_name == "generate_validation_report":
                try:
                    final_report = json.loads(tool_result)
                    print("✅ Report generated successfully!")
                except:
                    final_report = tool_result

            # Add tool result to messages
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": function_name,
                    "content": tool_result,
                }
            )

    # Print token summary
    print_token_summary(token_tracker)

    # Save everything
    output_data = {
        "run_id": run_id,
        "timestamp": datetime.utcnow().isoformat(),
        "token_usage": token_tracker,
        "context": conversation_context,
        "research_data": conversation_research_data,
        "conversation_messages": messages,
        "raw_steps": all_steps,
        "final_validation_report": final_report,
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    # Print final summary
    print(f"\n{'=' * 80}")
    print(f"VALIDATION COMPLETE")
    print(f"{'=' * 80}")
    print(f"Output saved to: {output_file}")
    print(f"Conversation turns: {turn}")
    print(f"{'=' * 80}")

    if final_report and isinstance(final_report, dict):
        print("\n✅ Validation report generated successfully!")
        print(
            f"Recommendation: {final_report.get('recommendation', {}).get('verdict', 'N/A')}"
        )
        print(
            f"Market Fit Score: {final_report.get('market_fit_score', {}).get('score', 'N/A')}/100"
        )

    return output_data


# Run the validation
if __name__ == "__main__":
    initial_idea = "I want to start an AI startup"

    result = run_validation_conversation(initial_idea)
