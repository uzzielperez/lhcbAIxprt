# Using RAG System in Cursor's AI Chat

You can ask Cursor's AI chat to query your RAG system! Here's how:

## Quick Start

### 1. Make sure the API server is running

In a terminal:
```bash
cd /Users/uzzielperez/Desktop/phanalysis-rag
source venv/bin/activate
export GROQ_API_KEY="your_groq_api_key"
python rag_api.py
```

### 2. Ask Cursor's chat to use the RAG

Just type in Cursor's AI chat sidebar:

```
Use the RAG API to answer: What is the branching ratio?
```

Or:

```
Query my RAG system: What is the branching ratio measured by this paper?
```

## Example Prompts for Cursor Chat

### Simple Query
```
Use the RAG API client to answer: What is the branching ratio?
```

### Query with ReAct
```
Use the RAG API with ReAct enabled to answer: What is the branching ratio measured by this paper?
```

### Multiple Questions
```
Use the RAG API to answer these questions:
1. What is the branching ratio?
2. What methodology was used?
3. What are the systematic uncertainties?
```

### Analysis Request
```
Use my RAG system to analyze this physics question: [your question here]
```

### Code + RAG
```
Help me write code that uses the RAG API to answer: What is the branching ratio?
Then run it and show me the results.
```

## How It Works

1. **You ask in Cursor chat**: "Use RAG to answer: [question]"
2. **Cursor generates code**: Uses `cursor_rag_client.py` to call the API
3. **RAG processes**: Your RAG system searches documents and generates answer
4. **Cursor shows result**: Displays the RAG response in chat

## Example Conversation

**You:**
```
Use the RAG API to answer: What is the branching ratio?
```

**Cursor will:**
- Import `cursor_rag_client`
- Call `query_rag("What is the branching ratio?")`
- Show you the response

**You:**
```
Now use ReAct agent to get a more comprehensive answer about the analysis methodology
```

**Cursor will:**
- Call with `enable_react=True`
- Show the iterative search results

## Tips

1. **Be explicit**: Say "Use the RAG API" or "Query my RAG system"
2. **Mention features**: "Use ReAct" or "Enable refinement" if you want those features
3. **Ask for code**: "Show me the code to query RAG" if you want to see how it works
4. **Combine with code**: "Use RAG to answer this, then help me write a function that uses it"

## Advanced Usage

### Ask Cursor to create a helper function
```
Create a function that uses my RAG API to answer physics questions. 
The function should use ReAct agent and return the response and sources.
```

### Ask Cursor to analyze code with RAG
```
Use my RAG system to help me understand this physics analysis code: [paste code]
```

### Ask Cursor to compare answers
```
Query my RAG system with and without ReAct for: What is the branching ratio?
Compare the two responses.
```

## Troubleshooting

**If Cursor can't find the RAG client:**
- Make sure `cursor_rag_client.py` is in your project
- Tell Cursor: "Use the file cursor_rag_client.py to query the RAG API"

**If connection fails:**
- Make sure the API server is running (`python rag_api.py`)
- Check the server is on `http://localhost:8000`

**If you want to see the code:**
- Ask: "Show me the code to query my RAG API"
- Or: "Write a Python script that uses the RAG API"

