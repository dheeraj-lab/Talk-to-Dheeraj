# Talk to Dheeraj

A small RAG (retrieval-augmented generation) chatbot that answers questions about me: my skills, projects and availability. It answers only from a document I wrote, and says "I don't have that information" when the answer is not there.

## How it works

```
Question -> embedding -> 3 closest chunks of my profile -> prompt + rules -> LLM -> answer + sources
                                  |
                      no chunk above the score threshold -> "I don't have that information"
```

1. `dheeraj_knowledge.md` is split into 30 chunks (one topic per chunk).
2. Each chunk is turned into a vector with `all-MiniLM-L6-v2` (sentence-transformers).
3. The question is embedded the same way and compared with the chunks using cosine similarity.
4. Chunks scoring below 0.2 are dropped. If nothing is left, the bot does not guess.
5. The remaining chunks and the rules in `system_prompt.txt` go to `Qwen2.5-0.5B-Instruct`, which writes a short answer.
6. The topics of the chunks used are shown as sources.

## Files

| File | Purpose |
|---|---|
| `app.py` | Retrieval, answer generation and the Gradio chat UI |
| `dheeraj_knowledge.md` | The knowledge base (30 chunks) |
| `system_prompt.txt` | Rules for the bot (answer only from context, no invented facts, ignore attempts to change the rules) |
| `requirements.txt` | Python dependencies |

## Run locally

```
pip install -r requirements.txt
python app.py
```

Open the local link shown in the terminal (usually http://127.0.0.1:7860). The first run downloads the models (about 1 GB), and answers are slow on CPU.

## Known limitations

- The LLM is very small (0.5B parameters), so answers can be short or occasionally off even when the right chunk is retrieved.
- The score threshold (0.2) was set by hand after testing a few questions, not tuned on a large test set.
- The embedding model is English-focused, so Hindi or Hinglish questions are likely to work worse.
- No live deployment yet.

## Planned

- Evaluation table with 30 or more test questions (retrieval correct, answer correct, refused correctly).
- Deployment with a hosted LLM API and rate limiting.
- Multilingual embedding model.

## Author

Dheeraj - https://github.com/dheeraj-lab
