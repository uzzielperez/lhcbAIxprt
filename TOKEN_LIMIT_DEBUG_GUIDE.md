# Token Limit Debug Guide

## What's Happening? 🐛

You're getting a **413 "Request too large"** error from Groq API. This means:

### The Problem:
- **Groq Free Tier Limit**: 6,000 tokens per minute (TPM)
- **Your Request**: 6,321 tokens (exceeds limit by 321 tokens)
- **Error Code**: 413 (Request Entity Too Large)

### What Causes This:
1. **Too many documents retrieved** - Your query matched many documents
2. **Documents too long** - Each document has a lot of text
3. **Memory context too large** - Chat history is included
4. **System prompt + query** - Base prompt adds tokens

---

## How to Debug It 🔍

### Step 1: Enable Debug Mode

In the sidebar, toggle **"Show Debug Info"** ON. This will show:
- 📊 Estimated token count
- 📄 Number of context documents
- 🔍 Context size details

### Step 2: Check What's Happening

**With Debug Mode ON**, you'll see:
```
📊 Estimated tokens: 6321
📄 Context docs: 5/5
```

This shows:
- How many tokens your request uses
- How many documents were retrieved
- If context was truncated

### Step 3: Understand the Flow

```
Your Query
    ↓
[SimpleTextSearch] → Retrieves documents (e.g., 5 docs)
    ↓
[Context Truncation] → Reduces to fit token limit (e.g., 3 docs)
    ↓
[Token Estimation] → Calculates total tokens
    ↓
[Groq API] → Checks if < 6000 tokens
    ↓
✅ Success OR ❌ 413 Error (if still too large)
```

---

## Automatic Fixes Applied ✅

I've added automatic fixes that:

### 1. **Context Truncation**
- Automatically truncates documents to fit token limit
- Limits to ~3000 tokens for context (leaves room for system prompt + response)
- Truncates individual documents if too long

### 2. **Memory Context Truncation**
- Limits memory context to 500 tokens
- Truncates chat history if too long

### 3. **Automatic Retry**
- If request fails with 413, automatically retries with 50% less context
- Up to 2 retries with progressively smaller context

### 4. **Better Error Messages**
- Shows exactly what went wrong
- Provides solutions
- Shows debug info (document count, token estimates)

---

## Solutions 🛠️

### Immediate Fixes:

#### 1. **Enable Debug Mode**
```
Sidebar → "Show Debug Info" → ON
```
This shows token counts so you can see what's happening.

#### 2. **Reduce Documents Retrieved**
The system now automatically limits context, but you can also:
- Ask more specific questions (fewer documents match)
- The system retrieves `k=3` documents by default

#### 3. **Wait for Rate Limit Reset**
- Groq TPM resets every minute
- If you hit the limit, wait 60 seconds and try again

### Long-term Solutions:

#### 1. **Upgrade Groq Tier**
- Free tier: 6,000 TPM
- Dev tier: Higher limits (check https://console.groq.com/settings/billing)
- Upgrade at: https://console.groq.com/settings/billing

#### 2. **Use Shorter Documents**
- Split long documents into smaller chunks
- The system automatically truncates, but shorter docs = better results

#### 3. **Reduce Memory Context**
- Turn off "Use conversation memory" for queries that don't need it
- This reduces token count

---

## What You'll See Now 🎯

### With Debug Mode ON:

**Before Query:**
```
📊 Estimated tokens: ~2800
📄 Context docs: 3/5
```

**If Request Fails:**
```
⚠️ Request too large, retrying with reduced context (attempt 1/2)...
```

**If Still Fails:**
```
❌ Request Too Large Error

Your query retrieved too much context (5 documents), exceeding Groq's free tier limit (6000 tokens/minute).

Solutions:
1. Reduce context: The system has automatically reduced context size. Try your query again.
2. Upgrade Groq: Upgrade to Dev Tier at https://console.groq.com/settings/billing
3. Shorter query: Try a more specific question that retrieves fewer documents
4. Wait: The rate limit resets every minute - try again in a moment

Debug Info:
- Documents retrieved: 5
- Documents used: 3
- Estimated tokens: ~6321

Error details: [full error message]
```

---

## Token Estimation 📊

### How Tokens Are Calculated:

**Rough estimation**: 1 token ≈ 4 characters (for English text)

**Example:**
- Query: "What is the LHC?" (15 chars) ≈ **4 tokens**
- Document: 2000 chars ≈ **500 tokens**
- System prompt: 800 chars ≈ **200 tokens**
- Memory context: 1000 chars ≈ **250 tokens**
- Response: 1000 tokens (max_tokens setting)

**Total**: ~1954 tokens ✅ (fits in 6000 limit)

### When It Goes Over:

**Example:**
- Query: "Tell me everything about CERN" (30 chars) ≈ **8 tokens**
- Documents: 5 docs × 2000 chars = 10,000 chars ≈ **2,500 tokens**
- System prompt: **200 tokens**
- Memory context: **500 tokens**
- Response: **1000 tokens**

**Total**: ~4,208 tokens ✅ (fits)

**But if documents are longer:**
- Documents: 5 docs × 5000 chars = 25,000 chars ≈ **6,250 tokens** ❌ (exceeds!)

This is why the system **automatically truncates** documents.

---

## Monitoring Token Usage 📈

### In Debug Mode:

**Sidebar shows:**
```
📊 Estimated tokens: 2800
📄 Context docs: 3/5
```

**This means:**
- Estimated ~2800 tokens (safe, under 6000 limit)
- 3 documents used out of 5 retrieved (2 were too long/truncated)

### What to Watch For:

**Safe:**
- ✅ Estimated tokens: < 4000 (leaves buffer)
- ✅ Context docs: 3-5 documents

**Warning:**
- ⚠️ Estimated tokens: 4000-5500 (close to limit)
- ⚠️ Context docs: 5+ documents

**Error:**
- ❌ Estimated tokens: > 6000 (will fail)
- ❌ Context docs: 10+ documents (too many)

---

## Tips for Avoiding Errors 💡

### 1. **Ask Specific Questions**
```
❌ Bad: "Tell me everything about CERN"
✅ Good: "What is the LHC and how does it work?"
```

### 2. **Use Shorter Queries**
- More specific = fewer documents matched
- Fewer documents = lower token count

### 3. **Disable Memory When Not Needed**
- Turn off "Use conversation memory" for standalone questions
- Reduces token count by ~200-500 tokens

### 4. **Wait Between Queries**
- If you hit rate limit, wait 60 seconds
- TPM resets every minute

### 5. **Use Debug Mode**
- Always see what's happening
- Catch issues before they cause errors

---

## Technical Details 🔧

### Token Limit Breakdown:

**Groq Free Tier:**
- **TPM**: 6,000 tokens per minute
- **RPM**: Requests per minute (varies by model)
- **Resets**: Every 60 seconds

**Your Request:**
- System prompt: ~200 tokens
- User query: ~50 tokens
- Context documents: ~2,500-5,000 tokens
- Memory context: ~200-500 tokens
- Response: ~1,000 tokens (max_tokens)

**Total**: ~4,000-7,000 tokens

### Automatic Mitigations:

1. **Context Truncation**: Limits to 3,000 tokens
2. **Memory Truncation**: Limits to 500 tokens
3. **Document Truncation**: Cuts long documents to ~500 chars
4. **Retry Logic**: Automatically retries with 50% less context

---

## Summary 📝

**What's happening:**
- Your requests are too large for Groq's free tier (6,000 TPM limit)
- The system now automatically truncates context to fit
- Better error messages show exactly what went wrong

**How to debug:**
1. Enable "Show Debug Info" in sidebar
2. Check token counts in sidebar
3. Look at error messages for details

**Solutions:**
1. ✅ Automatic truncation (already added)
2. ✅ Automatic retry with reduced context (already added)
3. ✅ Better error messages (already added)
4. ⚠️ Upgrade Groq tier (if you need higher limits)
5. ⚠️ Wait 60 seconds (rate limit resets)

**The system now handles this automatically!** Just enable debug mode to see what's happening. 🎉


