import sys
from importlib import import_module

sys.path.insert(0, r'C:\Users\ADMIN\OneDrive\Desktop\Face')
mods = ['src.feature_extraction','src.model','src.train','src.predict','src.app']
for m in mods:
    try:
        import_module(m)
        print(m, 'OK')
    except Exception as e:
        print(m, 'ERROR:', type(e).__name__, e)
