#!/bin/bash
# Modal pre-flight checklist — run before modal serve

echo "=== Modal Pre-flight Check ==="

# 1. Modal CLI installed + authenticated
echo -n "[1] Modal auth... "
modal token show > /dev/null 2>&1 && echo "✅" || echo "❌ run: modal setup"

# 2. HF secret exists
echo -n "[2] HF secret... "
modal secret list 2>/dev/null | grep -q "huggingface" && echo "✅" || echo "❌ run: modal secret create huggingface HF_TOKEN=hf_xxx"

# 3. Python syntax check
echo -n "[3] Syntax check... "
python3 -m py_compile serve.py && echo "✅" || echo "❌ fix syntax errors above"

# 4. Modal SDK deprecations — check for known bad patterns
echo -n "[4] Deprecated patterns... "
ISSUES=""
grep -q "modal.gpu\." serve.py && ISSUES="$ISSUES\n  ❌ modal.gpu.X() → use gpu=\"X\" string"
grep -q "container_idle_timeout" serve.py && ISSUES="$ISSUES\n  ❌ container_idle_timeout → scaledown_window"
grep -q "allow_concurrent_inputs" serve.py && ISSUES="$ISSUES\n  ❌ allow_concurrent_inputs → @modal.concurrent()"
grep -q "@modal.web_endpoint" serve.py && ISSUES="$ISSUES\n  ❌ @modal.web_endpoint → @modal.fastapi_endpoint"
[ -z "$ISSUES" ] && echo "✅" || echo -e "$ISSUES"

# 5. fastapi in image
echo -n "[5] fastapi[standard] in image... "
grep -q "fastapi" serve.py && echo "✅" || echo "❌ add fastapi[standard] to pip_install"

# 6. Modal volumes referenced
echo -n "[6] Volumes defined... "
grep -q "modal.Volume" serve.py && echo "✅" || echo "⚠️  no volumes — model redownloads every cold start"

echo ""
echo "=== Done. Fix any ❌ before modal serve ==="
