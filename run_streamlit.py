import os
import sys
from pathlib import Path

# Get the project root directory
project_root = Path(__file__).parent
src_path = project_root / 'src'

# Add project root and src to PYTHONPATH
os.environ['PYTHONPATH'] = f"{str(project_root)}{os.pathsep}{str(src_path)}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"

# Add to sys.path
sys.path.insert(0, str(src_path))
sys.path.insert(0, str(project_root))

# Now import and run Streamlit
import streamlit.web.cli as stcli

if __name__ == '__main__':
    sys.argv = ["streamlit", "run", "api/streamlit_app.py", "--server.port=8501"]
    sys.exit(stcli.main())