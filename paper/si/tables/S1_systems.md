| Model | Family | Setting | Output cap | Mean output tokens | Mean reasoning tokens | Missing final responses | Cost |
|---|---|---|---|---|---|---|---|
| gpt-4.1-mini-2025-04-14 | OpenAI | temperature 0 (exploratory experiments) | 2,048 | – | – | – | – |
| qwen2.5:7b | Qwen (open weight, local) | temperature 0, seed 0 | 2,048 | 5 | – | 1 | $0.00 |
| gpt-6-luna | OpenAI | reasoning effort none | 2,048 | 8 | 0 | 1 | $0.03 |
| gpt-6-luna | OpenAI | reasoning effort medium | 16,000 | 312 | 298 | 0 | $0.19 |
| gpt-6.2-sol | OpenAI | reasoning effort medium | 16,000 | 62 | 49 | 0 | $1.23 |
| gpt-6.2-astra | OpenAI | reasoning effort medium | 16,000 | 68 | 31 | 0 | $5.17 |
| claude-haiku-5-5 | Anthropic | thinking off | 2,048 | 302 | – | 0 | $0.19 |
| claude-sonnet-5-5 | Anthropic | thinking off | 2,048 | 316 | – | 0 | $4.00 |
| gemini-3.8-flash | Google | thinking level medium | 16,000 | 827 | 786 | 3 | $3.37 |
