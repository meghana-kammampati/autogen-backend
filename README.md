# AutoGen Multi-Agent Backend

A FastAPI backend orchestrating 10 AutoGen multi-agent workflows powered by Gemini 3.1 Flash-Lite via OpenAIChatCompletionClient.

## Setup & Local Run

1. Clone the repository:
   git clone <your-repo-url>
   cd <repo-folder>

2. Install dependencies:
   pip install -r requirements.txt

3. Set environment variables:
   export GEMINI_API_KEY="your_api_key_here"
   export GOOGLE_API_KEY="your_api_key_here"

4. Start the server:
   uvicorn app:app --host 0.0.0.0 --port 8000 --reload

## API Endpoints

All routes accept POST requests with JSON payload {"input": "..."} and return {"output": "..."}:

- /autogen/agent1 : Research Assistant (AssistantAgent + DuckDuckGo + Calculator)
- /autogen/agent2 : Writer and Critic Loop (RoundRobinGroupChat)
- /autogen/agent3 : Trip Planner with Memory & Review (ListMemory + Tools)
- /autogen/agent4 : Data Analyst (CodeExecutorAgent + LocalCommandLineCodeExecutor)
- /autogen/agent5 : Customer Support Desk (Swarm + Handoffs)
- /autogen/agent6 : Newsroom Desk (SelectorGroupChat + Notes + Fact Checker)
- /autogen/agent7 : Content Studio (GraphFlow Parallel Fan-Out / Fan-In)
- /autogen/agent8 : Company Intelligence Brief (SocietyOfMindAgent + Token Guard)
- /autogen/agent9 : Feature Factory (GraphFlow + CodeExecutor + State Persistence)
- /autogen/agent10: Autonomous Research Lab (Nested Teams + Orchestrator)
