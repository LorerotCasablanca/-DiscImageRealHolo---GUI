from pathlib import Path
import sys

root = Path(SPECPATH).parent
# Workers are loaded from loose source; include the standard library they may import.
skip = {"antigravity", "idlelib", "lib2to3", "tkinter", "turtle", "turtledemo", "ensurepip",
        "unittest", "venv", "this", "_tkinter", "distutils"}
stdlib = sorted(m for m in sys.stdlib_module_names if not m.startswith("_") and m not in skip
                and __import__("importlib").util.find_spec(m) is not None)
qt = ["Core", "Gui", "Widgets", "OpenGL", "OpenGLWidgets", "Svg", "Test", "Multimedia"]
a = Analysis([str(root / "app" / "run_gui.py")], hiddenimports=stdlib + ["PySide6.Qt" + m for m in qt],
             excludes=["discholo", "numpy", "scipy", "PIL", "cupy", "OpenGL", "tkinter", "matplotlib",
                       "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "setuptools", "pytest", "IPython"],
             datas=[], binaries=[])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="DiscImageRealHolo", console=False, upx=False,
          icon=str(root / "app" / "discholo" / "assets" / "app.ico"))
coll = COLLECT(exe, a.binaries, a.datas, name="DiscImageRealHolo", upx=False)
