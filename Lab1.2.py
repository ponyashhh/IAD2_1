
import numpy as np
import matplotlib.pyplot as plt
# Параметри варіанту
a, b, c = 0.4, 0.8, 0.5
eta_converge = 0.1  
eta_diverge = 1.45  
sigma_sq = 0        

R_x = np.array([[1.0, c], 
                [c, 1.0]])
r_xd = np.array([a, b])

# Функція вартості
def cost_function(w):
    return 0.5 * sigma_sq - np.dot(r_xd.T, w) + 0.5 * np.dot(w.T, np.dot(R_x, w))

# Градієнт
def gradient(w):
    return -r_xd + np.dot(R_x, w)

# Аналітичний розрахунок
w_star = np.linalg.inv(R_x).dot(r_xd)
print(f"Аналітичний оптимум w* (Нормальне рівняння): [{w_star[0]:.4f}, {w_star[1]:.4f}]")

# Алгоритми оптимізації
def gradient_descent(w_init, eta, iterations=50):
    w = w_init.copy()
    history = [w.copy()]
    for _ in range(iterations):
        grad = gradient(w)
        w = w - eta * grad
        history.append(w.copy())
    return np.array(history)

def adam_optimizer(w_init, eta, iterations=50, beta1=0.9, beta2=0.999, epsilon=1e-8):
    w = w_init.copy()
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    history = [w.copy()]
    for t in range(1, iterations + 1):
        grad = gradient(w)
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad ** 2)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        w = w - eta * m_hat / (np.sqrt(v_hat) + epsilon)
        history.append(w.copy())
    return np.array(history)

# Початкова точка для алгоритмів
w_init = np.array([-1.0, 1.5])


hist_gd_conv = gradient_descent(w_init, eta_converge, 50)
hist_gd_div = gradient_descent(w_init, eta_diverge, 10) 
hist_adam = adam_optimizer(w_init, eta_converge * 5, 50) 

print(f"ГС (eta={eta_converge}) результат: [{hist_gd_conv[-1][0]:.4f}, {hist_gd_conv[-1][1]:.4f}]")
print(f"Adam результат: [{hist_adam[-1][0]:.4f}, {hist_adam[-1][1]:.4f}]")

# Bізуалізація
w1_range = np.linspace(-1.5, 1.5, 100)
w2_range = np.linspace(0.0, 2.0, 100)
W1, W2 = np.meshgrid(w1_range, w2_range)
Z = np.zeros_like(W1)
for i in range(W1.shape[0]):
    for j in range(W1.shape[1]):
        Z[i, j] = cost_function(np.array([W1[i, j], W2[i, j]]))

fig = plt.figure(figsize=(18, 5))


ax1 = fig.add_subplot(131)
ax1.contour(W1, W2, Z, levels=30, cmap='viridis')
ax1.plot(hist_gd_conv[:, 0], hist_gd_conv[:, 1], 'r.-', label=f'ГС (eta={eta_converge})')
ax1.plot(hist_adam[:, 0], hist_adam[:, 1], 'b.-', label='Adam')
ax1.plot(w_star[0], w_star[1], 'k*', markersize=10, label='Оптимум w*')
ax1.set_title("2D: Траєкторії (Збіжність)")
ax1.legend()


ax2 = fig.add_subplot(132)
ax2.contour(W1, W2, Z, levels=30, cmap='viridis')
ax2.plot(hist_gd_div[:, 0], hist_gd_div[:, 1], 'm.-', label=f'ГС (eta={eta_diverge}) - Розбіжність')
ax2.plot(w_star[0], w_star[1], 'k*', markersize=10, label='Оптимум w*')
ax2.set_title("2D: Траєкторія (Розбіжність)")
ax2.legend()


ax3 = fig.add_subplot(133, projection='3d')
ax3.plot_surface(W1, W2, Z, cmap='viridis', alpha=0.6)
z_gd_conv = [cost_function(w) for w in hist_gd_conv]
ax3.plot(hist_gd_conv[:, 0], hist_gd_conv[:, 1], z_gd_conv, 'r.-', label='ГС Траєкторія', linewidth=2)
ax3.set_title("3D: Поверхня вартості")

plt.tight_layout()
plt.show()