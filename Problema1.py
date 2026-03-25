import numpy as np
import matplotlib.pyplot as plt

data = np.genfromtxt('qb_2004(1).csv', delimiter=',', skip_header=1, usecols=(2,3))

x = data[:, 0]
y = data[:, 1]
n = len(x)

# (a) Estimativas de minimos quadrados (inclinacao e intersecao)

x_mean = np.mean(x)
y_mean = np.mean(y)

b1 = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
b0 = y_mean - b1 * x_mean

print(" ")
print(f"(a) estimativas: coef. ang. (b1) = {b1:.4f}, intersecao (b0) = {b0:.4f}")
print(" ")

# (b) estimativa da pontuacao media para 7,5 jardas

x_b = 7.5
y_b = b0 + b1 * x_b

print(" ")
print(f"(b) estimativa da pontuacao media para 7,5 jardas: {y_b:.4f}")
print(" ")

# (c) mudança com a diminuicao de 1 jarda

mudanca = -b1

print(" ")
print(f"(c) mudanca esperada com a diminuicao de 1 jarda: {mudanca:.4f}")
print(" ")

# (d) valor ajustado e resíduo para x = 7,21

x_d = 7.21

index = np.where(np.isclose(x, 7.21))[0]

for idx in index:
    y_obs_d = y[idx]
    y_fit_d = b0 + b1 * x_d
    res_d = y_obs_d - y_fit_d
    print(" ")
    print(f"(d) ara x = 7.21 (obs {idx+1}): y observado = {y_obs_d:.2f}, y ajustado = {y_fit_d:.4f}, residual = {res_d:.4f}")
    print(" ")

# (e) tabela de residuos

y_fit = b0 + b1 * x
residual = y - y_fit

print(" ")
print("\n(e) Tabela de Resíduos:")
print(f"{'obs':<5} | {'x':<8} | {'y obs':<8} | {'y ajust':<8} | {'residual':<8}")
print("-" * 48)
for i in range(n):
    print(f"{i+1:<5} | {x[i]:<8.2f} | {y[i]:<8.2f} | {y_fit[i]:<8.2f} | {residual[i]:<8.4f}")
print(" ")

# graficos da analise de residuos
plt.figure(figsize=(12, 5))

# grafico de regressao:
plt.subplot(1, 2, 1)
plt.scatter(x, y, color='blue', label='Dados Observados')
plt.plot(x, y_fit, color='red', label='Reta de Regressão')
plt.xlabel('Jardas por tentativa (x)')
plt.ylabel('Pontuação (y)')
plt.title('Regressão Linear: Pontuação vs Jardas')
plt.legend()
plt.grid(True)

# residuos vs valores ajustados
plt.subplot(1, 2, 2)
plt.scatter(y_fit, residual, color='purple')
plt.axhline(y=0, color='black', linestyle='--')
plt.xlabel('Valores Ajustados (y^)')
plt.ylabel('Resíduos (e)')
plt.title('Análise de Resíduos')
plt.grid(True)

plt.tight_layout()
plt.show()