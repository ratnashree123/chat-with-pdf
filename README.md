# Chat with your PDF

Upload a PDF, ask questions, and get answers with page numbers (RAG).
## 🚀 [Click here to try the live app](https://ratnashree-pdf-chat.streamlit.app)

## 1. Install Python
Install Python 3.10 or newer from https://www.python.org/downloads/
On Windows, tick "Add python.exe to PATH" during installation.

## 2. Get a Gemini API key
Go to https://aistudio.google.com/apikey , sign in, create a key and copy it.
Never share it or upload it to GitHub.

## 3. Open the project
Unzip the folder. Open a terminal inside it.
(Windows: open the folder, type `cmd` in the address bar, press Enter.)

## 4. Set up (first time only)
Windows (Command Prompt):

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

Mac / Linux:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## 5. Run
    streamlit run app.py

Your browser opens at http://localhost:8501
Paste the key in the sidebar, upload a PDF, ask a question.
Next time: activate the environment (second line above), then run.
To stop: press Ctrl+C in the terminal.

## How it works
1. Read text from the PDF (pypdf)
2. Split into chunks of 1000 characters with 200 overlap
3. Create an embedding for each chunk
4. Keep embeddings in memory as a NumPy array
5. Find the 4 chunks closest to the question (cosine similarity)
6. The LLM answers using only those chunks

## Common problems
| Problem | Fix |
|---|---|
| `python` is not recognized | Reinstall Python and tick "Add to PATH" |
| `streamlit` is not recognized | Activate the environment (step 4) |
| API error 400 or 403 | Check the API key |
| API error 404 | Change the model name at the top of rag.py |
| API error 429 | Free limit reached. Wait, or use a smaller PDF |
| No text found | The PDF is scanned images. Use a text PDF |

## Limits
- Text only; tables and images may be read poorly.
- Each question is answered on its own (no follow-up memory).
- Do not upload private documents: free-tier data may be used by Google.

## Interview questions
- **What is RAG?** Retrieving relevant text first, then giving it to the LLM to answer.
- **Why chunk?** To send only the relevant parts, which is cheaper and more accurate.
- **Why overlap?** So a sentence cut at a boundary is not lost.
- **What is an embedding?** A list of numbers representing meaning.
- **Why no vector database?** NumPy is enough for one PDF. FAISS or ChromaDB suit large collections.
