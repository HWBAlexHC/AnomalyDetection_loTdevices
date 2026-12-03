
if [ ! -f ".venv/bin/activate" ]; then
    printf '%s\n' "ERROR: .venv is missing. Run: python3 -m venv .venv" >&2
    return 1 2>/dev/null || exit 1
fi

. .venv/bin/activate
unset PYTHONHOME
unset PYTHONPATH

# On windows its  python -m venv .venv
# and source .venv/Scripts/activate
