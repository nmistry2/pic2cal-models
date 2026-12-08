import sys
from ai_edge_quantizer import quantizer, recipe
src, dst = sys.argv[1], sys.argv[2]
q = quantizer.Quantizer(src)
q.load_quantization_recipe(recipe.dynamic_wi8_afp32())
q.quantize().export_model(dst)
print('ok', dst)
