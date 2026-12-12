"""Inline the actual external frontend files for set_content-based UI tests only."""
from pathlib import Path
def html_fixture(root):
    web=root/'web';s=(web/'index.html').read_text()
    s=s.replace('<link rel="stylesheet" href="/style.css">','<style>'+(web/'style.css').read_text()+'</style>')
    for name in ('morphology.js','optics.js','app.js'):
        s=s.replace(f'<script src="/{name}" defer></script>','<script>'+(web/name).read_text()+'</script>')
    return s
