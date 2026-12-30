# College Large Language Model

A recreated, working version of the educational LLM companion described in the
College Large Language Model mini-project report.

## Features

- Chapter summaries
- Interactive book-based Q&A
- Practical applications and coding exercises
- Learning progress tracker
- Local keyword retrieval from the reference book
- Optional OpenAI-powered answer generation

## Project structure

```text
college_llm_recreated/
├── app.py
├── requirements.txt
├── .env.example
├── README.md
└── data/
    └── book.txt
```

## Setup

### 1. Create a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the book dataset

Put the text of your reference data-science book into:

```text
data/book.txt
```

### 4. Configure the LLM

Set your API key.

Windows PowerShell:

```powershell
$env:OPENAI_API_KEY="YOUR_KEY"
```

Windows CMD:

```cmd
set OPENAI_API_KEY=YOUR_KEY
```

macOS/Linux:

```bash
export OPENAI_API_KEY="YOUR_KEY"
```

### 5. Run

```bash
streamlit run app.py
```

The browser will open the application.

## Important note

The report describes fine-tuning and a GPT-4-based approach, but it does not
contain the original source code, model checkpoint, exact dataset, API
configuration, hyperparameters, or original UI source. Therefore this is a
functional reconstruction based on the features and implementation plan
documented in the report, rather than a recovery of the exact lost code.
