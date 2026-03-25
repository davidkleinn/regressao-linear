import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D 

dados = np.genfromtxt('dose_radiacao_expandido.csv', delimiter=',', skip_header=1)

y = dados[:, 1]
x1 = dados[:, 2]
x2 = dados[:, 3]
n = len(y)

# ====================================================================
# item a
# ====================================================================

X_full = np.column_stack((np.ones(n), x1, x2))

beta_full = np.linalg.inv(X_full.T @ X_full) @ X_full.T @ y

beta0, beta1, beta2 = beta_full
print("=== Respostas do Problema 2 ===")
print(f"(a) Intercepto: {beta0:.4f}")
print(f"    Coef. Corrente (x1): {beta1:.4f}")
print(f"    Coef. Tempo (x2): {beta2:.4f}")

# ====================================================================
# item b
# ====================================================================
y_previsto_b = beta0 + (beta1 * 15) + (beta2 * 5)
print(f"(b) Previsão para 15 mAmp e 5 min: {y_previsto_b:.4f} rad")

# ====================================================================
# item c
# ====================================================================
y_hat_full = X_full @ beta_full

SST = np.sum((y - np.mean(y))**2)
SSE_full = np.sum((y - y_hat_full)**2)

R2_full = 1 - (SSE_full / SST)
print(f"(c) R2 do Modelo Completo: {R2_full:.4f}")

# ====================================================================
# item d
# ====================================================================
p = 2
R2_adj_full = 1 - ((1 - R2_full) * (n - 1) / (n - p - 1))
print(f"(d) R2 Ajustado do Modelo Completo: {R2_adj_full:.4f}")

# ====================================================================
# item e
# ====================================================================
X_alt = np.column_stack((np.ones(n), x1))
beta_alt = np.linalg.inv(X_alt.T @ X_alt) @ X_alt.T @ y

y_hat_alt = X_alt @ beta_alt
SSE_alt = np.sum((y - y_hat_alt)**2)
R2_alt = 1 - (SSE_alt / SST)
print(f"(e) R2 do Modelo Alternativo (só Corrente): {R2_alt:.4f}")

# ====================================================================
# item f
# ====================================================================
X_no_int = np.column_stack((x1, x2))
beta_no_int = np.linalg.inv(X_no_int.T @ X_no_int) @ X_no_int.T @ y

y_hat_no_int = X_no_int @ beta_no_int
SSE_no_int = np.sum((y - y_hat_no_int)**2)

SST_no_int = np.sum(y**2) 
R2_no_int = 1 - (SSE_no_int / SST_no_int)

RMSE_full = np.sqrt(SSE_full / n)
RMSE_no_int = np.sqrt(SSE_no_int / n)

print(f"(f) Modelo Sem Intercepto -> R2: {R2_no_int:.4f} | RMSE: {RMSE_no_int:.4f}")
print(f"    (Para comparar) Modelo Normal -> RMSE: {RMSE_full:.4f}")

# ====================================================================
# item h
# ====================================================================
MSE_full = SSE_full / n
MAE_full = np.mean(np.abs(y - y_hat_full))

MSE_alt = SSE_alt / n
RMSE_alt = np.sqrt(MSE_alt)
MAE_alt = np.mean(np.abs(y - y_hat_alt))

print("\n=== (h) Métricas de Erro ===")
print(f"COMPLETO -> MSE: {MSE_full:.2f} | RMSE: {RMSE_full:.2f} | MAE: {MAE_full:.2f}")
print(f"SÓ mAmp  -> MSE: {MSE_alt:.2f} | RMSE: {RMSE_alt:.2f} | MAE: {MAE_alt:.2f}")

fig = plt.figure(figsize=(18, 6))

# ====================================================================
# parte do gráfico
# ====================================================================

ax1 = fig.add_subplot(1, 3, 1, projection='3d')

ax1.scatter(x1, x2, y, color='blue', s=40, label='Dados Observados')

x1_range = np.linspace(np.min(x1), np.max(x1), 20)
x2_range = np.linspace(np.min(x2), np.max(x2), 20)
X1_mesh, X2_mesh = np.meshgrid(x1_range, x2_range)
Y_plane = beta0 + beta1 * X1_mesh + beta2 * X2_mesh

ax1.plot_surface(X1_mesh, X2_mesh, Y_plane, color='red', alpha=0.3)

ax1.set_xlabel('Corrente (mAmp)')
ax1.set_ylabel('Tempo (min)')
ax1.set_zlabel('Dose de Radiação (rad)')
ax1.set_title('Plano de Regressão 3D')


ax2 = fig.add_subplot(1, 3, 2)

residuos = y - y_hat_full
ax2.scatter(y_hat_full, residuos, color='purple', alpha=0.7)
ax2.axhline(0, color='black', linestyle='--')

ax2.set_xlabel('Valores Ajustados / Previstos (y^)')
ax2.set_ylabel('Resíduos (Erros)')
ax2.set_title('Resíduos vs Valores Ajustados')
ax2.grid(True)

ax3 = fig.add_subplot(1, 3, 3)

ax3.scatter(y, y_hat_full, color='green', alpha=0.7)

max_val = max(np.max(y), np.max(y_hat_full))
min_val = min(np.min(y), np.min(y_hat_full))
ax3.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', label='Reta de Previsão 100% Perfeita')

ax3.set_xlabel('Dose Real (y)')
ax3.set_ylabel('Dose Prevista pelo Modelo (y^)')
ax3.set_title('Real vs Previsto')
ax3.legend()
ax3.grid(True)

plt.tight_layout()
plt.show()