# Agentic AI Research Assistant

An AI-powered research platform that analyzes uploaded PDF documents using a multi-agent workflow, Retrieval-Augmented Generation (RAG), and evidence verification.

## Tech Stack

**Frontend**
- Next.js
- React
- TypeScript
- Tailwind CSS

**Backend**
- Python
- FastAPI
- Google Gemini API
- LangGraph
- Sentence Transformers
- FAISS
- PyMuPDF

## Implemented Features

- PDF upload and text extraction
- Document chunking and semantic embeddings
- FAISS-based vector search
- AI-powered research planning
- LangGraph-based multi-stage research workflow
- Research and analytical insights generation
- Evidence-based claim verification against uploaded documents
- Final answer synthesis
- Workflow execution trace
- Interactive research dashboard

## Agent Workflow

1. Planner Agent
2. Document Retrieval
3. Research Agent
4. Analysis Agent
5. Verification Agent
6. Synthesis Agent

## Project Structure

```text
agentic-ai-research-assistant/
├── backend/
│   ├── app/
│   ├── uploads/
│   ├── vector_store/
│   ├── .env.example
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app/
│   ├── package.json
│   └── .env.local.example
├── .gitignore
├── LICENSE
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.11+
- Node.js 20+
- Gemini API key

### 1. Clone the Repository

```powershell
git clone https://github.com/shahwaz-55/agentic-ai-research-assistant.git
cd agentic-ai-research-assistant
```

### 2. Backend Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
cd backend
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your Gemini API key and model configuration to `backend/.env`.

Start the backend:

```powershell
uvicorn app.main:app --reload
```

API Documentation: http://127.0.0.1:8000/docs

### 3. Frontend Setup

Open another terminal:

```powershell
cd frontend
npm install
Copy-Item .env.local.example .env.local
npm run dev
```

Frontend: http://localhost:3000

## Roadmap

- External Web Research Agent
- Combining document evidence with external web sources
- Human-in-the-loop approval
- Downloadable PDF research reports
- Research history and persistence
- Evaluation dashboard
- Authentication and authorization
- Production monitoring and observability

## Security

Never commit API keys, `.env` files, private PDFs, local vector indexes, virtual environments, or build artifacts.

See `.gitignore` for excluded files.

## Current Status

Portfolio MVP implemented and tested end-to-end. External web research and other roadmap features are not yet implemented.

## License

MIT License.
