# Loads the normal bashrc, then activates the project's venv.
[ -f ~/.bashrc ] && . ~/.bashrc
[ -f "$PWD/.venv/bin/activate" ] && . "$PWD/.venv/bin/activate"
