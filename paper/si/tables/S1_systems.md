| Model | Family | Setting | Output cap | Mean output tokens | Maximum output tokens | Mean reasoning tokens | Responses finished normally | Missing final responses | Cost |
|---|---|---|---|---|---|---|---|---|---|
| gpt-4.1-mini-2025-04-14 | OpenAI | temperature 0 (exploratory experiments) | 2,048 | – | – | – | – | – | – |
| qwen2.5:7b | Qwen (open weight, local) | temperature 0, seed 0 | 2,048 | 5 | 6 | – | 1,009 of 1,009 | 1 | $0.00 |
| gpt-6-luna | OpenAI | reasoning effort none | 2,048 | 8 | 78 | 0 | 1,013 of 1,013 | 1 | $0.03 |
| gpt-6-luna | OpenAI | reasoning effort medium | 16,000 | 312 | 1,344 | 298 | 1,010 of 1,010 | 0 | $0.19 |
| gpt-6.2-sol | OpenAI | reasoning effort medium | 16,000 | 62 | 350 | 49 | 1,008 of 1,008 | 0 | $1.23 |
| gpt-6.2-astra | OpenAI | reasoning effort medium | 16,000 | 68 | 316 | 31 | 1,008 of 1,008 | 0 | $5.17 |
| claude-haiku-5-5 | Anthropic | thinking off | 2,048 | 302 | 555 | – | 1,008 of 1,008 | 0 | $0.19 |
| claude-sonnet-5-5 | Anthropic | thinking off | 2,048 | 316 | 606 | – | 1,008 of 1,008 | 0 | $4.00 |
| gemini-3.8-flash | Google | thinking level medium | 16,000 | 827 | 4,169 | 786 | 1,005 of 1,012 | 3 | $3.37 |
