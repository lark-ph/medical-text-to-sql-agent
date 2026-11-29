# Database Setup

The two SQLite benchmark databases are intentionally excluded from Git:

- `EHRSQL/mimic_iii.sqlite`
- `EHRSQL/eicu.sqlite`

Download the preprocessed files from the upstream EHRSQL project:

https://github.com/glee4810/EHRSQL

Place both files directly under `EHRSQL/`. Their paths match `config.py`:

```text
EHRSQL/
  eicu.sqlite
  mimic_iii.sqlite
  test set JSON files
```

Run the application only after setting `DEEPSEEK_API_KEY`. Never commit `.env`
or a populated `outputs/api_cache.json`.
