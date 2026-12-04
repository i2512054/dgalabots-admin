```bash
python -m venv .bots
source .bots/bin/activate        # en Windows: .lab05\Scripts\activate
 
pip install -r requirements.txt

cp .env.example .env      # y coloca tu GEMINI_API_KEY
uvicorn main:app --reload
```
