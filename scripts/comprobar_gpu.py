"""Comprueba que PyTorch está instalado y si ve la tarjeta gráfica (GPU).

Uso (desde la carpeta principal del repositorio):
    python scripts/comprobar_gpu.py
"""
import time

import torch

print(f"Versión de PyTorch: {torch.__version__}")
print(f"¿Ve la GPU (CUDA)? {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    print("\nNo se ve la GPU. Se podrá entrenar igualmente, pero solo con la CPU.")
    raise SystemExit

print(f"Tarjeta: {torch.cuda.get_device_name(0)}")
print(f"Memoria de la tarjeta: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"Arquitecturas que soporta esta instalación: {torch.cuda.get_arch_list()}")

# Prueba de velocidad: multiplicar dos matrices grandes, en la CPU y en la GPU
N, VECES = 4000, 10
a = torch.randn(N, N)
b = torch.randn(N, N)

inicio = time.time()
for _ in range(VECES):
    a @ b
t_cpu = time.time() - inicio

a_gpu, b_gpu = a.cuda(), b.cuda()
a_gpu @ b_gpu                      # calentamiento: la primera vez siempre es lenta
torch.cuda.synchronize()
inicio = time.time()
for _ in range(VECES):
    a_gpu @ b_gpu
torch.cuda.synchronize()           # esperar a que la GPU termine de verdad
t_gpu = time.time() - inicio

print(f"\n{VECES} multiplicaciones de matrices {N}x{N}:")
print(f"  CPU: {t_cpu:.2f} s")
print(f"  GPU: {t_gpu:.2f} s   ({t_cpu / t_gpu:.0f} veces más rápida)")
