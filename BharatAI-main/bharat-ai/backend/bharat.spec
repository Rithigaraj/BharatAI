# PyInstaller spec for the Bharat AI backend.   Build:  scripts\build_backend.ps1
# Output: backend\dist\bharat-server\bharat-server.exe  (a folder, not one file: starts much faster)
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

hidden = (collect_submodules("uvicorn") + collect_submodules("app") +
          ["pydantic", "anyio._backends._asyncio"])
datas = [("app/lang/data", "app/lang/data"), ("../frontend", "frontend")]
binaries = []
for pkg in ("pdfminer", "pdfplumber", "pypdf", "pypdfium2", "pypdfium2_raw", "pytesseract", "PIL"):
    try:
        datas += collect_data_files(pkg)
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass

a = Analysis(["bharat_server.py"], pathex=["."], binaries=binaries, datas=datas, hiddenimports=hidden,
             excludes=["tkinter", "matplotlib", "scipy", "pandas", "IPython", "pytest", "torch"], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="bharat-server", console=True, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="bharat-server", upx=False)
