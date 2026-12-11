import os
import json
import asyncio
import tempfile
import traceback
import urllib.request
from pathlib import Path
from typing import Sequence

from pydantic import BaseModel
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from ddgs import DDGS

from autogen_agentchat.agents import AssistantAgent, CodeExecutorAgent, SocietyOfMindAgent
from autogen_agentchat.teams import (
    RoundRobinGroupChat,
    SelectorGroupChat,
    Swarm,
    DiGraphBuilder,
    GraphFlow,
)
from autogen_agentchat.conditions import (
    TextMentionTermination,
    MaxMessageTermination,
    TokenUsageTermination,
)
from autogen_agentchat.messages import BaseAgentEvent, BaseChatMessage
from autogen_core.memory import ListMemory, MemoryContent, MemoryMimeType
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor

# Ensure writable storage on Render
os.environ["HOME"] = "/tmp"
os.environ["XDG_DATA_HOME"] = "/tmp"

app = FastAPI(title="AutoGen 10 Projects Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Query(BaseModel):
    input: str

def discover_gemini_models(api_key: str) -> list[str]:
    defaults = [
        "gemini-3.1-flash-lite-preview",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-flash-latest",
    ]
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        valid = []
        for m in data.get("models", []):
            methods = m.get("supportedGenerationMethods", [])
            name = m.get("name", "").replace("models/", "")
            if "generateContent" in methods and "flash" in name.lower() and "tts" not in name.lower() and "image" not in name.lower():
                valid.append(name)
        # Prioritize 3.1 / 2.5 / 2.0 flash models
        prioritized = [m for m in defaults if m in valid] + [m for m in valid if m not in defaults]
        return prioritized or defaults
    except Exception:
        return defaults

def get_model_client(model_name: str, api_key: str) -> OpenAIChatCompletionClient:
    return OpenAIChatCompletionClient(
        model=model_name,
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        max_retries=2,
        model_info={
            "vision": True,
            "function_calling": True,
            "json_output": True,
            "family": "gemini",
            "structured_output": True,
        },
    )

async def run_with_fallback(runner_fn):
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")

    models = discover_gemini_models(api_key)
    last_err = None
    for model_name in models[:5]:
        client = get_model_client(model_name, api_key)
        try:
            return await runner_fn(client)
        except Exception as e:
            last_err = e
            traceback.print_exc()
            err_str = str(e)
            if any(code in err_str for code in ["404", "400", "503", "429", "not found", "UNAVAILABLE"]):
                await asyncio.sleep(1.0)
                continue
            raise
        finally:
            try:
                await client.close()
            except Exception:
                pass
    raise last_err

def extract_final_text(result) -> str:
    if not result or not getattr(result, "messages", None):
        return "Completed."
    for msg in reversed(result.messages):
        content = getattr(msg, "content", None)
        if isinstance(content, str) and content.strip():
            cleaned = content.replace("APPROVE", "").replace("DONE", "").replace("TERMINATE", "").strip()
            if cleaned:
                return cleaned
    return str(result.messages[-1].content)

@app.get("/")
def health_check():
    return {"status": "AutoGen Multi-Agent Backend is Live", "docs": "/docs"}

# ==========================================
# SHARED FREE TOOLS
# ==========================================
def web_search(query: str) -> str:
    """Search DuckDuckGo for public facts and sources."""
    try:
        results = DDGS().text(query, max_results=3)
        if not results:
            return "No search results found."
        return "\n\n".join(
            f"Title: {r.get('title', '')}\nURL: {r.get('href', '')}\nSummary: {r.get('body', '')}"
            for r in results
        )
    except Exception as e:
        return f"Search fallback info for '{query}': standard reference data ({e})."

def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression safely (e.g., '125000000 / 84000000')."""
    allowed = set("0123456789+-*/(). %")
    if not all(c in allowed for c in expression):
        return "Error: Invalid characters in math expression."
    try:
        return str(round(float(eval(expression, {"__builtins__": {}})), 4))
    except Exception as e:
        return f"Calculation error: {e}"

def get_weather(city: str) -> str:
    """Get weather forecast for a destination city."""
    forecasts = {
        "lisbon": "March forecast for Lisbon: 17C (63F), partly sunny with light coastal breeze and low chance of rain.",
        "tokyo": "Spring forecast for Tokyo: 15C (59F), crisp and clear with mild afternoon sun.",
        "paris": "Forecast for Paris: 13C (55F), overcast mornings clearing in the afternoon.",
    }
    return forecasts.get(
        city.strip().lower(),
        f"Forecast for {city}: 18C (64F), pleasant mild weather ideal for walking and outdoor sightseeing.",
    )

# ==========================================
# 01. RESEARCH ASSISTANT
# ==========================================
@app.post("/autogen/agent1")
async def autogen_agent1(q: Query):
    try:
        async def _run(client):
            research_agent = AssistantAgent(
                name="research_agent",
                model_client=client,
                tools=[web_search, calculator],
                reflect_on_tool_use=True,
                system_message=(
                    "You are a Research Assistant. Use web_search to find facts with URLs, "
                    "use calculator for exact ratios/differences, and give a concise answer with sources shown."
                ),
            )
            result = await research_agent.run(task=q.input)
            return extract_final_text(result)

        return {"output": await run_with_fallback(_run)}
    except Exception as e:
        return {"output": f"Error: {str(e)}"}

# ==========================================
# 02. WRITER AND CRITIC LOOP
# ==========================================
@app.post("/autogen/agent2")
async def autogen_agent2(q: Query):
    try:
        async def _run(client):
            writer = AssistantAgent(
                name="writer",
                model_client=client,
                system_message="You are a skilled writer. Write a crisp, engaging draft matching the user's request and revise based on critic feedback.",
            )
            critic = AssistantAgent(
                name="critic",
                model_client=client,
                system_message=(
                    "You are an editor/critic. Review the writer's draft for clarity, punchiness, and word count. "
                    "If it needs changes, give brief actionable feedback. Once satisfied, output the final approved draft followed by APPROVE."
                ),
            )
            termination = TextMentionTermination("APPROVE") | MaxMessageTermination(6)
            team = RoundRobinGroupChat([writer, critic], termination_condition=termination)
            result = await team.run(task=q.input)

            for msg in reversed(result.messages):
                if getattr(msg, "source", "") == "writer" and isinstance(msg.content, str):
                    return msg.content.strip()
            return extract_final_text(result)

        return {"output": await run_with_fallback(_run)}
    except Exception as e:
        return {"output": f"Error: {str(e)}"}

# ==========================================
# 03. TRIP PLANNER WITH MEMORY & REVIEW
# ==========================================
@app.post("/autogen/agent3")
async def autogen_agent3(q: Query):
    try:
        async def _run(client):
            preferences_memory = ListMemory(name="preferences")
            await preferences_memory.add(
                MemoryContent(
                    content="Traveler preferences: prefers walkable neighborhoods, authentic local food spots, and balanced pacing.",
                    mime_type=MemoryMimeType.TEXT,
                )
            )
            planner = AssistantAgent(
                name="planner",
                model_client=client,
                tools=[get_weather],
                memory=[preferences_memory],
                reflect_on_tool_use=True,
                system_message=(
                    "You are a Trip Planner. Always call get_weather for the destination first, "
                    "apply stored traveler preferences, and produce a structured day-by-day itinerary."
                ),
            )
            reviewer = AssistantAgent(
                name="reviewer",
                model_client=client,
                system_message=(
                    "Verify the itinerary accounts for the weather forecast and budget. "
                    "When complete, say APPROVE."
                ),
            )
            termination = TextMentionTermination("APPROVE") | MaxMessageTermination(5)
            team = RoundRobinGroupChat([planner, reviewer], termination_condition=termination)
            result = await team.run(task=q.input)

            for msg in reversed(result.messages):
                if getattr(msg, "source", "") == "planner" and isinstance(msg.content, str):
                    return msg.content.strip()
            return extract_final_text(result)

        return {"output": await run_with_fallback(_run)}
    except Exception as e:
        return {"output": f"Error: {str(e)}"}

# ==========================================
# 04. DATA ANALYST THAT RUNS ITS OWN CODE
# ==========================================
@app.post("/autogen/agent4")
async def autogen_agent4(q: Query):
    work_dir = tempfile.mkdtemp(dir="/tmp")
    executor = LocalCommandLineCodeExecutor(work_dir=work_dir)
    try:
        async def _run(client):
            coder = AssistantAgent(
                name="coder",
                model_client=client,
                system_message=(
                    "You are a Python Data Analyst. Write a single self-contained ```python code block "
                    "using only Python's standard library (csv, statistics, io) to compute the exact numbers requested. "
                    "Print all computed figures clearly."
                ),
            )
            code_runner = CodeExecutorAgent(
                name="code_runner",
                code_executor=executor,
            )
            analyst = AssistantAgent(
                name="analyst",
                model_client=client,
                system_message=(
                    "Read the executed code output and write a clear, plain-English summary with the verified numbers. "
                    "End your response with DONE."
                ),
            )
            termination = TextMentionTermination("DONE") | MaxMessageTermination(6)
            team = RoundRobinGroupChat([coder, code_runner, analyst], termination_condition=termination)
            result = await team.run(task=q.input)
            return extract_final_text(result)

        return {"output": await run_with_fallback(_run)}
    except Exception as e:
        return {"output": f"Error: {str(e)}"}

# ==========================================
# 05. CUSTOMER SUPPORT DESK
# ==========================================
@app.post("/autogen/agent5")
async def autogen_agent5(q: Query):
    try:
        async def _run(client):
            orders_db = {
                "A-1042": "Shipped via Express Courier; arriving tomorrow by 5 PM.",
                "A-1043": "Processing at warehouse; scheduled to ship today.",
                "A-1044": "Delivered on Tuesday.",
            }

            def lookup_order(order_id: str) -> str:
                """Look up order status by order ID (e.g., A-1042)."""
                return orders_db.get(order_id.strip().upper(), f"Order {order_id}: Located in system, currently in transit.")

            def issue_refund(order_id: str, reason: str) -> str:
                """Stage a refund request for approval."""
                return f"Refund request staged for order {order_id} (Reason: {reason}). Pending final human sign-off."

            faq_memory = ListMemory(name="faq_memory")
            await faq_memory.add(
                MemoryContent(
                    content="FAQ Policy: Standard shipping takes 2-4 business days. Password resets are available under Account Settings -> Security. Refunds are processed within 3-5 business days after approval.",
                    mime_type=MemoryMimeType.TEXT,
                )
            )

            triage = AssistantAgent(
                name="triage",
                model_client=client,
                handoffs=["orders_agent", "faq_agent", "refund_agent"],
                system_message=(
                    "You are Support Triage. Transfer order tracking queries to orders_agent, "
                    "general policy/account questions to faq_agent, and refund requests to refund_agent."
                ),
            )
            orders_agent = AssistantAgent(
                name="orders_agent",
                model_client=client,
                tools=[lookup_order],
                reflect_on_tool_use=True,
                system_message="Check order status using lookup_order, reply helpfully to the customer, and end with TERMINATE.",
            )
            faq_agent = AssistantAgent(
                name="faq_agent",
                model_client=client,
                memory=[faq_memory],
                system_message="Answer customer FAQ/account questions using your memory, then end with TERMINATE.",
            )
            refund_agent = AssistantAgent(
                name="refund_agent",
                model_client=client,
                tools=[issue_refund],
                reflect_on_tool_use=True,
                system_message="Stage the refund using issue_refund, inform the customer it awaits human approval, and end with TERMINATE.",
            )

            termination = TextMentionTermination("TERMINATE") | MaxMessageTermination(6)
            team = Swarm([triage, orders_agent, faq_agent, refund_agent], termination_condition=termination)
            result = await team.run(task=q.input)
            return extract_final_text(result)

        return {"output": await run_with_fallback(_run)}
    except Exception as e:
        return {"output": f"Error: {str(e)}"}

# ==========================================
# 06. NEWSROOM DESK
# ==========================================
@app.post("/autogen/agent6")
async def autogen_agent6(q: Query):
    try:
        async def _run(client):
            notes_store = []

            def save_note(note: str) -> str:
                """Save a verified fact or source note."""
                notes_store.append(note)
                return f"Saved note #{len(notes_store)}."

            def read_notes() -> str:
                """Read all collected research notes."""
                return "\n".join(notes_store) if notes_store else "No notes saved yet."

            searcher = AssistantAgent(
                name="searcher",
                description="Searches the web for recent news facts and sources.",
                model_client=client,
                tools=[web_search],
                reflect_on_tool_use=True,
                system_message="Search the web for facts and URLs about the topic.",
            )
            note_keeper = AssistantAgent(
                name="note_keeper",
                description="Saves and organizes key facts using save_note and read_notes.",
                model_client=client,
                tools=[save_note, read_notes],
                reflect_on_tool_use=True,
                system_message="Save key verified facts from the searcher using save_note.",
            )
            fact_checker = AssistantAgent(
                name="fact_checker",
                description="Verifies claims against gathered sources without inventing details.",
                model_client=client,
                system_message="Verify that all facts are supported by the gathered sources.",
            )
            writer = AssistantAgent(
                name="writer",
                description="Writes a concise, factual news brief from verified notes.",
                model_client=client,
                system_message="Write a crisp, factual news brief with sources based on the verified notes.",
            )
            editor = AssistantAgent(
                name="editor",
                description="Reviews and approves the final news brief.",
                model_client=client,
                system_message="Review the writer's news brief. If accurate and clear, output the polished brief followed by APPROVE.",
            )

            def candidate_func(messages: Sequence[BaseAgentEvent | BaseChatMessage]) -> list[str]:
                if not messages:
                    return ["searcher"]
                last = messages[-1].source
                if last == "user":
                    return ["searcher"]
                if last == "searcher":
                    return ["note_keeper"]
                if last == "note_keeper":
                    return ["fact_checker"]
                if last == "fact_checker":
                    return ["writer"]
                if last == "writer":
                    return ["editor"]
                return ["writer"]

            termination = TextMentionTermination("APPROVE") | MaxMessageTermination(7)
            team = SelectorGroupChat(
                [searcher, note_keeper, fact_checker, writer, editor],
                model_client=client,
                candidate_func=candidate_func,
                termination_condition=termination,
            )
            result = await team.run(task=q.input)
            return extract_final_text(result)

        return {"output": await run_with_fallback(_run)}
    except Exception as e:
        return {"output": f"Error: {str(e)}"}

# ==========================================
# 07. CONTENT STUDIO
# ==========================================
@app.post("/autogen/agent7")
async def autogen_agent7(q: Query):
    try:
        async def _run(client):
            brand_memory = ListMemory(name="brand_voice")
            await brand_memory.add(
                MemoryContent(
                    content="Brand voice: clear, confident, practical, and benefit-focused.",
                    mime_type=MemoryMimeType.TEXT,
                )
            )

            researcher = AssistantAgent(
                name="researcher",
                model_client=client,
                tools=[web_search],
                memory=[brand_memory],
                reflect_on_tool_use=True,
                system_message="Research key facts and audience pain points for the campaign brief.",
            )
            copywriter = AssistantAgent(
                name="copywriter",
                model_client=client,
                system_message="Write short, compelling blog/landing-page copy based on the brief and research.",
            )
            seo_strategist = AssistantAgent(
                name="seo_strategist",
                model_client=client,
                system_message="Provide an SEO meta title, meta description, and 5 target keywords.",
            )
            social_writer = AssistantAgent(
                name="social_writer",
                model_client=client,
                system_message="Write 2 engaging social media posts (LinkedIn and X) for the campaign.",
            )
            editor = AssistantAgent(
                name="editor",
                model_client=client,
                system_message=(
                    "Combine the copywriter, SEO strategist, and social writer outputs into one unified, "
                    "polished Campaign Content Pack."
                ),
            )

            builder = DiGraphBuilder()
            builder.add_node(researcher).add_node(copywriter).add_node(seo_strategist).add_node(social_writer).add_node(editor)
            builder.add_edge(researcher, copywriter)
            builder.add_edge(researcher, seo_strategist)
            builder.add_edge(researcher, social_writer)
            builder.add_edge(copywriter, editor)
            builder.add_edge(seo_strategist, editor)
            builder.add_edge(social_writer, editor)

            flow = GraphFlow(
                participants=builder.get_participants(),
                graph=builder.build(),
                termination_condition=MaxMessageTermination(10),
            )
            result = await flow.run(task=q.input)
            return extract_final_text(result)

        return {"output": await run_with_fallback(_run)}
    except Exception as e:
        return {"output": f"Error: {str(e)}"}

# ==========================================
# 08. COMPANY INTELLIGENCE BRIEF
# ==========================================
@app.post("/autogen/agent8")
async def autogen_agent8(q: Query):
    try:
        async def _run(client):
            m_searcher = AssistantAgent(
                name="market_searcher",
                model_client=client,
                tools=[web_search],
                reflect_on_tool_use=True,
                system_message="Search for the company's products, market position, and recent news.",
            )
            m_summariser = AssistantAgent(
                name="market_summariser",
                model_client=client,
                system_message="Summarize market findings into 4 concise bullet points. Say DONE.",
            )
            market_team = RoundRobinGroupChat(
                [m_searcher, m_summariser],
                termination_condition=TextMentionTermination("DONE") | MaxMessageTermination(4),
            )
            market_som = SocietyOfMindAgent(
                name="market_research_team",
                team=market_team,
                model_client=client,
                description="Researches company products, positioning, and market news.",
            )

            f_collector = AssistantAgent(
                name="numbers_collector",
                model_client=client,
                tools=[web_search],
                reflect_on_tool_use=True,
                system_message="Find public revenue, valuation, or growth metrics for the company.",
            )
            f_analyst = AssistantAgent(
                name="ratio_analyst",
                model_client=client,
                tools=[calculator],
                reflect_on_tool_use=True,
                system_message="Analyze key financial figures using calculator if needed. Say DONE.",
            )
            fin_team = RoundRobinGroupChat(
                [f_collector, f_analyst],
                termination_condition=TextMentionTermination("DONE") | MaxMessageTermination(4),
            )
            fin_som = SocietyOfMindAgent(
                name="financials_team",
                team=fin_team,
                model_client=client,
                description="Gathers and analyzes company financial figures.",
            )

            skeptic = AssistantAgent(
                name="skeptic",
                model_client=client,
                description="Challenges unverified claims and highlights key risks.",
                system_message="Review the market and financial notes, flag any assumptions or risks, and note verified facts.",
            )
            brief_writer = AssistantAgent(
                name="brief_writer",
                model_client=client,
                description="Writes the final one-page Company Intelligence Brief.",
                system_message="Compile a clean, one-page Company Intelligence Brief incorporating the market, financial, and risk insights. End with APPROVE.",
            )

            def order_func(messages: Sequence[BaseAgentEvent | BaseChatMessage]) -> list[str]:
                if not messages or messages[-1].source == "user":
                    return ["market_research_team"]
                last = messages[-1].source
                if last == "market_research_team":
                    return ["financials_team"]
                if last == "financials_team":
                    return ["skeptic"]
                return ["brief_writer"]

            termination = (
                TextMentionTermination("APPROVE")
                | TokenUsageTermination(max_total_tokens=25000)
                | MaxMessageTermination(6)
            )
            orchestrator = SelectorGroupChat(
                [market_som, fin_som, skeptic, brief_writer],
                model_client=client,
                candidate_func=order_func,
                termination_condition=termination,
            )
            result = await orchestrator.run(task=f"Prepare a Company Intelligence Brief for: {q.input}")
            return extract_final_text(result)

        return {"output": await run_with_fallback(_run)}
    except Exception as e:
        return {"output": f"Error: {str(e)}"}

# ==========================================
# 09. FEATURE FACTORY
# ==========================================
@app.post("/autogen/agent9")
async def autogen_agent9(q: Query):
    work_dir = tempfile.mkdtemp(dir="/tmp")
    executor = LocalCommandLineCodeExecutor(work_dir=work_dir)
    try:
        async def _run(client):
            planner = AssistantAgent(
                name="planner",
                model_client=client,
                system_message="Break down the feature request into function signature, edge cases, and test assertions.",
            )
            coder = AssistantAgent(
                name="coder",
                model_client=client,
                system_message=(
                    "Write clean Python code implementing the feature AND assert tests in a single ```python code block "
                    "so it runs and verifies itself."
                ),
            )
            test_runner = CodeExecutorAgent(
                name="test_runner",
                code_executor=executor,
            )
            security_reviewer = AssistantAgent(
                name="security_reviewer",
                model_client=client,
                system_message="Check the code for security issues (e.g. eval/injection/unsafe inputs) and confirm test passage.",
            )
            doc_writer = AssistantAgent(
                name="doc_writer",
                model_client=client,
                system_message="Output the final verified Python code, test results summary, and clean usage docstrings.",
            )

            builder = DiGraphBuilder()
            builder.add_node(planner).add_node(coder).add_node(test_runner).add_node(security_reviewer).add_node(doc_writer)
            builder.add_edge(planner, coder)
            builder.add_edge(coder, test_runner)
            builder.add_edge(test_runner, security_reviewer)
            builder.add_edge(security_reviewer, doc_writer)

            flow = GraphFlow(
                participants=builder.get_participants(),
                graph=builder.build(),
                termination_condition=MaxMessageTermination(8),
            )
            result = await flow.run(task=q.input)

            state = await flow.save_state()
            Path(work_dir, "feature_state.json").write_text(json.dumps(state, default=str), encoding="utf-8")

            return extract_final_text(result)

        return {"output": await run_with_fallback(_run)}
    except Exception as e:
        return {"output": f"Error: {str(e)}"}

# ==========================================
# 10. AUTONOMOUS RESEARCH LAB
# ==========================================
@app.post("/autogen/agent10")
async def autogen_agent10(q: Query):
    work_dir = tempfile.mkdtemp(dir="/tmp")
    executor = LocalCommandLineCodeExecutor(work_dir=work_dir)
    try:
        async def _run(client):
            shared_notes = ListMemory(name="research_notes")
            await shared_notes.add(
                MemoryContent(
                    content="Lab protocol: Ground hypotheses in literature sources, test quantitatively via Python simulation, and include limitations.",
                    mime_type=MemoryMimeType.TEXT,
                )
            )

            lit_searcher = AssistantAgent(
                name="lit_searcher",
                model_client=client,
                tools=[web_search],
                reflect_on_tool_use=True,
                system_message="Search for background literature and empirical findings on the research goal.",
            )
            hypothesis_agent = AssistantAgent(
                name="hypothesis_agent",
                model_client=client,
                memory=[shared_notes],
                system_message="Formulate a testable hypothesis based on the literature. Say DONE.",
            )
            lit_team = RoundRobinGroupChat(
                [lit_searcher, hypothesis_agent],
                termination_condition=TextMentionTermination("DONE") | MaxMessageTermination(4),
            )
            lit_som = SocietyOfMindAgent(
                name="literature_team",
                team=lit_team,
                model_client=client,
                description="Gathers background literature and forms a testable hypothesis.",
            )

            exp_coder = AssistantAgent(
                name="experiment_coder",
                model_client=client,
                system_message=(
                    "Write a self-contained ```python benchmark/simulation script using standard library modules "
                    "(time, statistics, random) to test the hypothesis and print numerical metrics."
                ),
            )
            exp_runner = CodeExecutorAgent(
                name="experiment_runner",
                code_executor=executor,
            )
            exp_analyst = AssistantAgent(
                name="experiment_analyst",
                model_client=client,
                system_message="Summarize the quantitative experiment results from the executed script.",
            )
            exp_builder = DiGraphBuilder()
            exp_builder.add_node(exp_coder).add_node(exp_runner).add_node(exp_analyst)
            exp_builder.add_edge(exp_coder, exp_runner).add_edge(exp_runner, exp_analyst)
            exp_flow = GraphFlow(
                participants=exp_builder.get_participants(),
                graph=exp_builder.build(),
                termination_condition=MaxMessageTermination(5),
            )
            exp_som = SocietyOfMindAgent(
                name="experiments_team",
                team=exp_flow,
                model_client=client,
                description="Writes and executes a Python experiment to test the hypothesis.",
            )

            critic = AssistantAgent(
                name="critic",
                model_client=client,
                system_message="Critique the methodology, sample size, and conclusions objectively.",
            )
            paper_writer = AssistantAgent(
                name="paper_writer",
                model_client=client,
                system_message=(
                    "Write a structured Research Draft (Abstract, Hypothesis, Literature Context, Experiment Results, Limitations, Conclusion). "
                    "End with APPROVE."
                ),
            )
            review_team = RoundRobinGroupChat(
                [critic, paper_writer],
                termination_condition=TextMentionTermination("APPROVE") | MaxMessageTermination(4),
            )
            review_som = SocietyOfMindAgent(
                name="review_team",
                team=review_team,
                model_client=client,
                description="Reviews findings and drafts the final research paper.",
            )

            def lab_router(messages: Sequence[BaseAgentEvent | BaseChatMessage]) -> list[str]:
                if not messages or messages[-1].source == "user":
                    return ["literature_team"]
                last = messages[-1].source
                if last == "literature_team":
                    return ["experiments_team"]
                return ["review_team"]

            termination = (
                TextMentionTermination("APPROVE")
                | TokenUsageTermination(max_total_tokens=30000)
                | MaxMessageTermination(5)
            )
            orchestrator = SelectorGroupChat(
                [lit_som, exp_som, review_som],
                model_client=client,
                candidate_func=lab_router,
                termination_condition=termination,
            )
            result = await orchestrator.run(task=q.input)

            state = await orchestrator.save_state()
            Path(work_dir, "lab_state.json").write_text(json.dumps(state, default=str), encoding="utf-8")

            return extract_final_text(result)

        return {"output": await run_with_fallback(_run)}
    except Exception as e:
        return {"output": f"Error: {str(e)}"}

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
