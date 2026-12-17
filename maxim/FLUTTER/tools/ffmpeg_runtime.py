"""Shared, cached FFmpeg discovery. No installation or network I/O here."""
import argparse
import functools
import os
from pathlib import Path
import shutil
import subprocess
import sys

HARDWARE_ENCODERS = ('av1_nvenc','h264_nvenc','av1_amf','h264_amf',
                     'av1_qsv','h264_qsv','av1_vaapi','h264_vaapi','h264_videotoolbox')


def platform_encoders(platform=None):
    """Compiled codec names are not evidence of runtime hardware availability."""
    platform = sys.platform if platform is None else platform
    families = (('nvenc','amf','qsv') if platform == 'win32' else
                ('nvenc','amf','qsv','vaapi') if platform.startswith('linux') else
                ('videotoolbox',) if platform == 'darwin' else ())
    return tuple(name for name in HARDWARE_ENCODERS if name.rsplit('_',1)[1] in families)


def vaapi_devices():
    """Probe render nodes, not a hard-coded card index. Permissions are never changed."""
    if not sys.platform.startswith('linux'): return ()
    return tuple(str(p) for p in sorted(Path('/dev/dri').glob('renderD*'))
                 if os.access(p,os.R_OK|os.W_OK))


def candidates():
    override = os.environ.get('FLUTTER_FFMPEG')
    if override:
        yield override
        return  # An explicit override is authoritative, even when broken.
    path = shutil.which('ffmpeg')
    if path: yield path
    if os.name != 'nt': return
    # WinGet portable packages may be present before the parent shell refreshes PATH.
    for var, suffix in (('LOCALAPPDATA','Microsoft/WinGet'),('ProgramFiles','WinGet')):
        root = os.environ.get(var)
        if not root: continue
        base = Path(root)/suffix
        yield str(base/'Links'/'ffmpeg.exe')
        for pkg in sorted((base/'Packages').glob('Gyan.FFmpeg*'), reverse=True):
            for exe in sorted(pkg.glob('*/bin/ffmpeg.exe'), reverse=True): yield str(exe)
    for var in ('LOCALAPPDATA','ProgramFiles'):
        root = os.environ.get(var)
        if root: yield str(Path(root)/'Microsoft'/'WinGet'/'Links'/'ffmpeg.exe')


def inspect(path):
    try:
        p = subprocess.run([path,'-hide_banner','-encoders'],capture_output=True,text=True,errors='replace',timeout=8,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if p.returncode: return None
        names = {line.split()[1] for line in p.stdout.splitlines() if line.startswith(' V') and len(line.split())>1}
        if not names: return None
        return {'path':path,'encoders':sorted(names.intersection(HARDWARE_ENCODERS))}
    except (OSError,subprocess.TimeoutExpired): return None


@functools.lru_cache(maxsize=1)
def runtime():
    fallback = None; seen = set()
    for path in candidates():
        path = shutil.which(path) or path
        key = os.path.normcase(os.path.abspath(path))
        if key in seen: continue
        seen.add(key)
        info = inspect(path)
        if not info: continue
        if set(info['encoders']).intersection(platform_encoders()): return info
        if fallback is None: fallback = info
    return fallback or {'path':None,'encoders':[]}


def ffmpeg_path(): return runtime()['path']


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hardware-path',action='store_true',help='Only return a build with compiled hardware encoders')
    a=p.parse_args();info=runtime()
    if info['path'] and (not a.hardware_path or set(info['encoders']).intersection(platform_encoders())): print(info['path'])
