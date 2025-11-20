# AI Chatbot with Playwright Integration

A modern chatbot application built with FastAPI backend and Streamlit frontend, powered by Google Vertex AI Gemini model, with integrated Playwright MCP server support.

## Features

- **AI Chatbot**: Interactive chat interface powered by Google Vertex AI Gemini 2.0 Flash
- **Playwright Integration**: Test agent and script generation endpoints with MCP server support
- **Modern UI**: Clean Streamlit-based frontend with real-time status indicators
- **Production Ready**: Comprehensive error handling, logging, and input validation

## Prerequisites

- Python 3.8+
- Google Cloud Project with Vertex AI API enabled
- Node.js and npm (for Playwright MCP server)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd mcp_projects
```

2. Install backend dependencies:
```bash
cd backend
pip install fastapi uvicorn vertexai python-dotenv pydantic
```

3. Install frontend dependencies:
```bash
cd ../frontend
pip install streamlit requests python-dotenv
```

## Configuration

Create a `.env` file in the project root or respective directories:

### Backend Environment Variables

```env
GOOGLE_GENAI_USE_VERTEXAI=true
GOOGLE_CLOUD_PROJECT=your-project-id
GOOGLE_CLOUD_LOCATION=us-central1
CORS_ALLOWED_ORIGINS=http://localhost:8501
```

### Frontend Environment Variables

```env
GOOGLE_GENAI_USE_VERTEXAI=true
CHATBACKEND_URL=http://localhost:8090/chat
BACKEND_BASE_URL=http://localhost:8090
```

## Usage

### Start Backend Server

```bash
cd backend
python main.py
```

The backend will start on `http://localhost:8090`

### Start Frontend Application

```bash
cd frontend
streamlit run app.py
```

The frontend will be available at `http://localhost:8501`

## Project Structure

```
mcp_projects/
├── backend/
│   ├── main.py          # FastAPI backend server
│   └── mcp.json         # MCP server configuration
├── frontend/
│   └── app.py            # Streamlit frontend application
└── README.md
```

## API Endpoints

### Chat Endpoint
- **POST** `/chat`
- Request: `{"message": "your message", "context": "optional context"}`
- Response: `{"response": "AI generated response"}`

### Playwright Test Agent
- **POST** `/playwright/test-agent`
- Request: `{"prompt": "test scenario"}`
- Response: `{"status": "success", "summary": "...", "steps": [...], "logs": [...]}`

### Playwright Script Generation
- **POST** `/playwright/script-agent`
- Request: `{"prompt": "script description"}`
- Response: `{"status": "success", "summary": "...", "script": "..."}`

## License

This project is provided as-is for demonstration purposes.

