"""Inline the actual external frontend files for set_content-based UI tests only."""
import re
def html_fixture(root):
    web=root/'web';s=(web/'index.html').read_text(encoding='utf8')
    s=re.sub(r'<link\b[^>]*href="/style\.css"[^>]*>',lambda _: '<style>'+(web/'style.css').read_text(encoding='utf8')+'</style>',s)
    for name in ('morphology.js','optics.js','environments.js','analysis-wire.js','discovery.js','field-view.js','app.js','videos.js','native-presenter.js'):
        s=re.sub(r'<script\b[^>]*src="/'+re.escape(name)+r'"[^>]*></script>',lambda _: '<script>'+(web/name).read_text(encoding='utf8')+'</script>',s)
    return s
