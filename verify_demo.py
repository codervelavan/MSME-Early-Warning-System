"""Run after generate_data.py and train_demo.py from the repository directory."""
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

df = pd.read_csv('msme_consumption.csv')
assert df.shape == (2880, 10)
assert df.msme_id.nunique() == 80
assert not df.duplicated(['msme_id', 'month']).any()
assert (df.groupby('msme_id').size() == 36).all()
assert np.isfinite(df.consumption_kwh).all() and (df.consumption_kwh > 0).all()
checks = ['2880 monthly rows', '80 enterprises', 'unique enterprise/month', '36 months each', 'finite positive consumption']
app = AppTest.from_file('streamlit_app.py', default_timeout=60).run()
assert not app.exception, app.exception
for page in ['Dashboard', 'Risk Analysis', 'Alerts', 'AI Chatbot']:
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, app.exception
    checks.append(f'{page} renders')
app.sidebar.radio[0].set_value('AI Chatbot').run()
app.text_input[0].set_value('Explain the synthetic change').run()
app.button[0].click().run()
assert not app.exception
assert any('change in avg kWh' in element.value for element in app.markdown)
checks.append('rule-based advisor emits data-derived response')
app.sidebar.radio[0].set_value('Dashboard').run()
app.sidebar.selectbox[0].set_value('District_1').run()
assert not app.exception
checks.append('district filter renders')
present = set(zip(df.district, df.sector))
empty_pair = next((d,s) for d in sorted(df.district.unique()) for s in sorted(df.sector.unique()) if (d,s) not in present)
app.sidebar.selectbox[0].set_value(empty_pair[0]).run()
app.sidebar.selectbox[1].set_value(empty_pair[1]).run()
assert not app.exception
assert any('No synthetic enterprises' in element.value for element in app.info)
checks.append('empty combined filters show a message')
app.sidebar.selectbox[0].set_value('All').run()
app.sidebar.selectbox[1].set_value('All').run()
assert not app.exception
checks.append('filters reset successfully')
result = {'executed_at_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
          'checks_passed': checks, 'count': len(checks),
          'scope': 'Synthetic data integrity and Streamlit AppTest; not visual browser QA or model accuracy.'}
Path('evidence').mkdir(exist_ok=True)
Path('evidence/verification.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
