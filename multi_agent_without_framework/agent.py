import json
from typing import Dict, List, Optional
from datetime import datetime

from openai import OpenAI

client = OpenAI(
    api_key="",
    base_url="https://api.x.ai/v1",
    timeout=60,
)


class MockResponse:
    def __init__(self):
        self.output = [{"type": "text", "text": "Mock response"}]


COLLECTION_ID = ""


# ============================================
# CONVERSATION STATE
# ============================================
class ConversationState:
    def __init__(self):
        self.messages: List[Dict] = []
        self.context: Dict = {}
        self.research_done: bool = False
        self.research_data: Dict = {}
        self.stage: str = "INITIAL"  # INITIAL, QUESTIONING, REPORT_READY

    def add_message(self, role: str, content: str):
        self.messages.append(
            {"role": role, "content": content, "timestamp": datetime.now().isoformat()}
        )

    def update_context(self, new_info: Dict):
        self.context.update(new_info)

    def get_recent_messages(self, limit: int = 6) -> List[Dict]:
        return self.messages[-limit:]


# ============================================
# STEP 1: RESEARCH FUNCTION
# ============================================
def do_research(idea: str) -> Dict:
    """Performs research using file_search and web_search"""

    query = f"""
Idea: {idea}

Research objectives:
- Existing competitors
- Market demand signals
- Technical feasibility
- Known limitations or risks
"""

    RESEARCH_PROMPT = """You are a research agent for an idea validation system.

Your task is to research the given idea using the available tools.

Rules:
- Use file_search to look for relevant information in the internal knowledge base.
- Use web_search to gather factual information from the internet.
- You must use BOTH file_search (internal KB) and web_search (internet).
- Do not give opinions or recommendations.
- Do not validate or judge the idea.

Output requirements:
- Return STRICT JSON only.
- Summarize findings into short factual statements.
- Clearly separate: competitors, market_signals, technical_feasibility, risks
- If information is missing, state "No data found"

JSON format:
{
  "competitors": ["list of competitors"],
  "market_signals": ["list of market indicators"],
  "technical_feasibility": "summary",
  "risks": ["list of risks"],
  "data_sources": ["KB", "Web"]
}
"""

    print("\n🔍 Researching your idea...")

    response = client.responses.create(
        model="grok-4-fast-reasoning",
        input=[
            {"role": "system", "content": RESEARCH_PROMPT},
            {"role": "user", "content": query},
        ],
        tools=[
            {
                "type": "file_search",
                "vector_store_ids": [COLLECTION_ID],
                "max_num_results": 10,
            },
            {
                "type": "web_search",
                "enable_image_understanding": False,
            },
            {"type": "code_interpreter"},
        ],
        max_output_tokens=1600,
    )

    # Extract text from response
    research_text = extract_text_from_response(response)

    try:
        research_data = json.loads(clean_json(research_text))
        print("✅ Research completed")
        return research_data
    except json.JSONDecodeError:
        print("⚠️  Research returned non-JSON, using raw text")
        return {"raw_research": research_text}


def generate_final_report(state: ConversationState) -> dict:
    """
    Generates the final structured idea validation report as JSON.
    """

    history = "\n".join(f"{m['role']}: {m['content']}" for m in state.messages[-6:])

    REPORT_PROMPT = f"""
You are an idea validation report generator.

Generate a FINAL STRUCTURED JSON REPORT
based strictly on the provided context and research.

Rules:
- Do NOT ask questions
- Do NOT invent facts
- Do NOT leave fields empty unless information is missing
- If information is missing, return null
- Output MUST be valid JSON
- No markdown
- No explanations

CONVERSATION HISTORY:
{history}

KNOWN CONTEXT:
{json.dumps(state.context, indent=2)}

RESEARCH DATA:
{json.dumps(state.research_data, indent=2)}

OUTPUT JSON SCHEMA (STRICT):

{{
  "business_idea_summary": {{
    "title": "",
    "one_liner": "",
    "category": "",
    "countries": ""
  }},
  "recommendation": {{
    "verdict": "",
    "subtext": "",
    "sentiment": ""
  }},
  "market_fit_score": {{
    "score": 0,
    "summary": "",
    "scoring_factors_for_chart": {{
      "data": []
    }},
    "market_trend_for_chart": {{
      "data": []
    }}
  }},
  "tam_display": {{
    "value": 0,
    "label": ""
  }},
  "estimated_product_price": {{
    "consumer_retail_price": 0,
    "note": ""
  }},
  "problem_statement": {{
    "description": "",
    "quantification_for_table": {{
      "data": []
    }},
    "current_solutions_analysis": {{
      "summary": "",
      "competitors": []
    }}
  }},
  "solution_approach": {{
    "description": "",
    "key_features": [],
    "tech_stack_recommendation": {{
      "frontend": null,
      "backend": null,
      "database": null,
      "ai_modules": null,
      "devops": null
    }}
  }}
}}
"""

    response = client.responses.create(
        model="grok-4-fast-reasoning",
        input=[{"role": "user", "content": REPORT_PROMPT}],
        max_output_tokens=3000,
    )

    report_text = extract_text_from_response(response)

    try:
        return json.loads(clean_json(report_text))
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"Final report generation failed. Raw output:\n{report_text}"
        ) from e


# ============================================
# STEP 2: QUESTION OR REPORT DECISION
# ============================================
def decide_next_action(
    state: ConversationState, research_data: Dict, user_message: str
) -> Dict:
    """Decides whether to ask questions or generate report"""

    # Build conversation history
    history = "\n".join(
        [f"{msg['role']}: {msg['content']}" for msg in state.get_recent_messages()]
    )

    DECISION_PROMPT = f"""
You are an idea analysis signal generator.

You do NOT decide actions.
You only evaluate certainty and risk.

INPUT DATA:
Conversation history:
{history}

Known context:
{json.dumps(state.context, indent=2)}

Research data:
{json.dumps(research_data, indent=2)}

User's latest message:
{user_message}

TASK:
1. Estimate how confident you are that the idea is fully understood.
2. Identify remaining CRITICAL missing information.
3. Estimate risk of proceeding with wrong assumptions.
4. If something critical is missing, propose ONE clarification question.

CRITICAL FIELDS:
- target_audience
- problem_solving
- unique_value
- monetization
- budget
- timeline

RULES:
- Do NOT decide next action.
- Do NOT generate reports.
- Do NOT ask multiple questions.
- Do NOT repeat already answered info.

RETURN STRICT JSON ONLY:

{{
  "confidence_score": 0.0,
  "risk_level": "LOW",
  "missing_critical": [],
  "suggested_question": null,
  "reason": "short explanation"
}}
"""

    history = "\n".join(
        [f"{msg['role']}: {msg['content']}" for msg in state.get_recent_messages()]
    )

    response = client.responses.create(
        model="grok-4-fast-reasoning",
        input=[{"role": "user", "content": DECISION_PROMPT}],
        max_output_tokens=800,
    )

    decision_text = extract_text_from_response(response)

    try:
        return json.loads(clean_json(decision_text))
    except json.JSONDecodeError:
        return {
            "confidence_score": 0.3,
            "risk_level": "HIGH",
            "missing_critical": ["unknown"],
            "suggested_question": "Can you clarify your idea further?",
            "reason": "Fallback due to parsing error",
        }


# ============================================
# STEP 3: DYNAMIC CONTEXT UPDATE
# ============================================
def extract_info_from_user_message(user_message: str, current_context: Dict) -> Dict:
    """Extracts structured info from free-form user text"""

    EXTRACTION_PROMPT = f"""Extract structured information from the user's message.

CURRENT CONTEXT:
{json.dumps(current_context, indent=2)}

USER MESSAGE:
{user_message}

Extract any of these if mentioned:
- target_audience
- problem_solving
- unique_value
- budget
- monetization
- timeline
- technical_requirements
- team_size
- competitors_known
- market_validation

Return STRICT JSON:
{{
    "extracted": {{"key": "value"}},
    "confidence": "high" or "medium" or "low"
}}

Only include keys where you found clear information.
"""

    response = client.responses.create(
        model="grok-4-fast-reasoning",
        input=[{"role": "user", "content": EXTRACTION_PROMPT}],
        max_output_tokens=500,
    )

    extraction_text = extract_text_from_response(response)

    try:
        result = json.loads(clean_json(extraction_text))
        return result.get("extracted", {})
    except json.JSONDecodeError:
        return {}


# ============================================
# HELPER FUNCTIONS
# ============================================
def extract_text_from_response(response) -> str:
    """Extracts text from Grok response object"""
    final_text = ""

    outputs = getattr(response, "output", None)
    if not outputs:
        return ""

    for output in outputs:
        content = getattr(output, "content", None)
        if content:
            for part in content:
                text = getattr(part, "text", None)
                if text:
                    final_text += text
        else:
            text = getattr(output, "text", None)
            if text:
                final_text += text

    return final_text


def clean_json(text: str) -> str:
    """Removes markdown code blocks from JSON"""
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    return text.strip()


def print_separator():
    print("\n" + "=" * 60 + "\n")


def decide_next_step_from_signals(signal: Dict) -> str:
    confidence = signal.get("confidence_score", 0)
    risk = signal.get("risk_level", "HIGH")
    missing = signal.get("missing_critical", [])

    if risk == "HIGH":
        return "ASK_QUESTION"

    if confidence < 0.75:
        return "ASK_QUESTION"

    if len(missing) >= 2:
        return "ASK_QUESTION"

    return "GENERATE_REPORT"


# ============================================
# MAIN CHAT LOOP
def interactive_chat():
    """Main interactive chat loop"""

    print("🚀 Idea Validation Assistant")
    print("Type your business idea to get started!")
    print("Type 'quit' to exit\n")

    state = ConversationState()

    while True:
        print_separator()

        user_input = input("You: ").strip()

        if user_input.lower() in {"quit", "exit", "q"}:
            print("\n👋 Goodbye!")
            break

        if not user_input:
            continue

        state.add_message("user", user_input)

        # ============================================
        # STEP 1: RESEARCH (ONLY ONCE)
        # ============================================
        if not state.research_done:
            research_data = do_research(user_input)
            state.research_data = research_data
            state.research_done = True
            state.update_context(
                {
                    "idea_summary": user_input,
                    "research_completed": True,
                }
            )

        # ============================================
        # STEP 2: EXTRACT STRUCTURED INFO FROM USER
        # ============================================
        extracted_info = extract_info_from_user_message(user_input, state.context)
        if extracted_info:
            state.update_context(extracted_info)

        # ============================================
        # STEP 3: GET LLM SIGNALS (NO ACTION DECISION)
        # ============================================
        signal = decide_next_action(
            state,
            state.research_data,
            user_input,
        )

        # ============================================
        # STEP 4: SYSTEM DECIDES NEXT STEP
        # ============================================
        next_step = decide_next_step_from_signals(signal)

        print("\nAssistant:", end=" ")

        # ============================================
        # STEP 5: RESPOND
        # ============================================
        if next_step == "ASK_QUESTION":
            question = signal.get("suggested_question")

            if question:
                print(question)
                state.add_message("assistant", question)
                state.stage = "QUESTIONING"
            else:
                print("Could you clarify your idea a bit more?")
                state.add_message(
                    "assistant",
                    "Could you clarify your idea a bit more?",
                )

        elif next_step == "GENERATE_REPORT":
            report = generate_final_report(state)

            print(json.dumps(report))
            state.add_message("assistant", report)
            state.stage = "REPORT_READY"

            with open("validation_report.json", "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)

            print("\n📄 Report saved to validation_report.md")
            print("\n💡 You can continue chatting to refine the report!")

        else:
            print("I'm processing your information...")
            state.add_message("assistant", "Processing...")

        # ============================================
        # DEBUG: CONTEXT SNAPSHOT
        # ============================================
        if state.context:
            print(f"\n📊 Context keys: {list(state.context.keys())}")


# ============================================
# EXAMPLE PROGRAMMATIC FLOW (for testing)
# ============================================
def example_automated_flow():
    """Example showing automated conversation flow"""

    state = ConversationState()

    conversation = [
        "I want to build an AI-powered fitness app",
        "It's for busy professionals aged 30-45 who struggle to find time for the gym",
        "Budget is around $50k and I want to launch in 6 months",
        "Freemium model - free basic features, $15/month for premium AI coaching",
    ]

    for i, message in enumerate(conversation):
        print(f"\n{'=' * 60}")
        print(f"TURN {i + 1}")
        print(f"{'=' * 60}")
        print(f"\nUser: {message}")

        state.add_message("user", message)

        # First message - research
        if not state.research_done:
            research_data = do_research(message)
            state.research_data = research_data
            state.research_done = True
            state.update_context({"idea_summary": message})

        # Extract info
        extracted = extract_info_from_user_message(message, state.context)
        state.update_context(extracted)

        # Decide
        decision = decide_next_action(state, state.research_data, message)

        if decision.get("extracted_info"):
            state.update_context(decision["extracted_info"])

        # Respond
        print(f"\nAssistant: ", end="")
        if decision["action"] == "ASK_QUESTIONS":
            for q in decision.get("questions", []):
                print(f"- {q}")
        else:
            print(decision.get("report", "Generating report..."))


# ============================================
# RUN THE DEMO
# ============================================
if __name__ == "__main__":
    # Choose your mode:

    # Mode 1: Interactive chat (recommended)
    interactive_chat()

    # Mode 2: Automated example (for testing)
    # example_automated_flow()
