import simulate_dynamic_escape as s
import traceback
try:
    s.main()
except Exception:
    traceback.print_exc()
    raise
