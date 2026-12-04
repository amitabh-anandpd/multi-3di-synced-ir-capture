"""Re-save MANO_RIGHT.pkl (made under numpy 2 by tools/convert_mano.py) so numpy 1 can load it: reads it with
numpy._core mapped to numpy.core, writes it again with this numpy. Run in HaMeR's own (numpy 1) environment.

  python tools/mano_np1.py <in.pkl> <out.pkl>
"""
import pickle
import sys


class U(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class(module.replace("numpy._core", "numpy.core"), name)


d = U(open(sys.argv[1], "rb"), encoding="latin1").load()
pickle.dump(d, open(sys.argv[2], "wb"), protocol=2)
print("MANO file re-saved for numpy", __import__("numpy").__version__)
