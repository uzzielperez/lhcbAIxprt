# How to Use RAG in Cursor's Chat

Cursor's chat can't directly connect to your local API, but you can use it in these ways:

## Method 1: Ask Cursor to Run the Script

In Cursor's chat, type:

```
Run this Python code to query my RAG system:

import sys
sys.path.insert(0, '/Users/uzzielperez/Desktop/phanalysis-rag')
from cursor_rag_client import query_rag

result = query_rag("What is the branching ratio measured by this paper?", enable_react=True)
print(result['response'])
```

## Method 2: Use the Simple Interface

Ask Cursor:

```
Execute the file rag_chat_interface.py with the question: "What is the branching ratio measured by this paper?"
```

Or:

```
Run: python /Users/uzzielperez/Desktop/phanalysis-rag/rag_chat_interface.py "What is the branching ratio measured by this paper?"
```

## Method 3: Create a Helper Function in Your Code

Ask Cursor to create a function in your current file:

```
Create a function that queries my RAG system. Use the file cursor_rag_client.py from /Users/uzzielperez/Desktop/phanalysis-rag
```

Then Cursor will generate code like:

```python
import sys
sys.path.insert(0, '/Users/uzzielperez/Desktop/phanalysis-rag')
from cursor_rag_client import query_rag

def ask_rag(question: str):
    """Query the RAG system"""
    result = query_rag(question, enable_react=True)
    return result['response']

# Use it
answer = ask_rag("What is the branching ratio measured by this paper?")
print(answer)
```

## Method 4: Direct Terminal Command

Ask Cursor:

```
Run this command in the terminal: python /Users/uzzielperez/Desktop/phanalysis-rag/query_rag_direct.py
```

## Best Practice: Create a Helper File

Create a file `ask_rag.py` in your project:

```python
#!/usr/bin/env python3
import sys
sys.path.insert(0, '/Users/uzzielperez/Desktop/phanalysis-rag')
from cursor_rag_client import query_rag

def ask(question: str, use_react: bool = True):
    """Ask the RAG system a question"""
    result = query_rag(question, enable_react=use_react)
    print("Response:", result['response'])
    print("Sources:", result['sources'])
    return result

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        ask(" ".join(sys.argv[1:]))
    else:
        ask("What is the branching ratio measured by this paper?")
```

Then ask Cursor:
```
Run ask_rag.py with the question: "What is the branching ratio?"
```

## Important: Server Must Be Running

Before any of these work, make sure the RAG API server is running:

```bash
cd /Users/uzzielperez/Desktop/phanalysis-rag
source venv/bin/activate
export GROQ_API_KEY="your_key"
python rag_api.py
```

## Quick Test

Ask Cursor's chat:

```
Can you run this Python code? It queries my local RAG API:

import sys
sys.path.insert(0, '/Users/uzzielperez/Desktop/phanalysis-rag')
from cursor_rag_client import query_rag
result = query_rag("Hello, can you hear me?", enable_react=False)
print(result['response'])
```

